import os
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from hs2p import SlideSpec

from slide2vec.runtime import (
    artifacts_collect,
    batching,
    cpu_budget,
    distributed_stage,
    embedding,
    embedding_persist,
    embedding_pipeline,
    feature_identity,
    hierarchical,
    manifest,
    patient_pipeline,
    persist_callbacks,
    persistence,
    process_list,
    slide_encode,
    tiling,
    tiling_pipeline,
)
from slide2vec.api import (
    EmbeddedPatient,
    EmbeddedSlide,
    ExecutionOptions,
    PreprocessingConfig,
    RunResult,
)
from slide2vec.artifacts import (
    HierarchicalEmbeddingArtifact,
    SlideEmbeddingArtifact,
    TileEmbeddingArtifact,
    load_array,
)
from slide2vec.encoders.registry import (
    encoder_registry,
    resolve_patch_size,
)
from slide2vec.runtime.model_settings import canonicalize_model_name
from slide2vec.runtime.types import LoadedModel
from slide2vec.runtime.encoder_input_contract import EncoderInputContract
from slide2vec.runtime.pooled_encoder_input import PooledEncoderInputPlan
from slide2vec.progress import emit_progress

from slide2vec.runtime.hierarchical import num_embedding_items


def load_model(
    *,
    name: str,
    encoder_input: EncoderInputContract,
    device: str = "auto",
    output_variant: str | None = None,
    allow_non_recommended_settings: bool = False,
    token: str | None = None,
) -> LoadedModel:
    # There is deliberately no ``dynamic_img_size`` parameter: variable encoder input is a
    # *derived* fact of the declared geometry (see EncoderInputContract), not something a
    # caller hand-passes. Hand-passing it was unverified in both directions — silently
    # dropped by encoders whose constructor lacks the parameter, and never checked against
    # the size actually fed to the encoder.
    # ``encoder_input`` is required and deliberately has no default: the transform a
    # run encodes through is a contract the caller states, never something load_model
    # infers from an absent argument. See EncoderInputContract for the two regimes.
    if not isinstance(encoder_input, EncoderInputContract):
        raise TypeError(
            "load_model requires an explicit encoder-input contract: pass "
            "encoder_input=EncoderInputContract.declared_pooled(...) / "
            ".declared_dense(...) when the caller states the encoder input geometry it "
            "wants, or EncoderInputContract.given() "
            "when the caller supplies pixels it never requested and the encoder's "
            f"shipped transform is the contract; got {encoder_input!r}"
        )
    name = canonicalize_model_name(name)
    # A declared plan is resolved against ONE model's preset, patch geometry, and
    # variable-input capability. Applying it to another model would skip exactly those
    # checks: the constructor kwargs are name-guarded, but the normalization-only
    # transform is not, so a mismatched contract silently reaches the encoder. Hard
    # error rather than silent no-op.
    if encoder_input.plan is not None and encoder_input.plan.encoder_name != name:
        raise ValueError(
            f"Encoder-input contract was declared for "
            f"'{encoder_input.plan.encoder_name}' but the model being loaded is "
            f"'{name}'. Declared geometry is validated against the encoder it names; "
            "resolve a contract for this model instead of reusing another's."
        )
    info = encoder_registry.info(name)
    resolved_level = info["level"]

    # Never call ``huggingface_hub.login()`` here. Every encoder resolves its auth
    # through the process-global ``huggingface_hub.get_token()``, which reads
    # ``HF_TOKEN`` from the environment ahead of any stored token file, so an
    # exported ``HF_TOKEN`` is all the hub needs. ``login()`` additionally rewrites a
    # shared ``stored_tokens`` file without a lock; under distributed extraction every
    # rank re-runs load_model per chunk and the concurrent truncate/re-read races,
    # crashing runs with ``ValueError: Token ... not found``.
    if token is not None:
        os.environ["HF_TOKEN"] = token

    encoder_cls = encoder_registry.require(name)
    # Pass allow_non_recommended_settings ONLY to encoders whose constructor accepts it
    # (e.g. H-optimus needs it to opt into the variable input size its model card advises
    # against; most encoders take no such parameter). Limited to that one named param on
    # purpose — not a generic kwargs passthrough — so load_model stays a narrow
    # construction contract; every other setting comes from the encoder-input contract.
    import inspect

    ctor_params = inspect.signature(encoder_cls.__init__).parameters
    extra_kwargs: dict = {}
    if "allow_non_recommended_settings" in ctor_params:
        extra_kwargs["allow_non_recommended_settings"] = allow_non_recommended_settings
    contract_kwargs = encoder_input.construction_kwargs_for(name)
    if contract_kwargs:
        missing_params = set(contract_kwargs) - set(ctor_params)
        if missing_params:
            missing_text = ", ".join(sorted(missing_params))
            raise ValueError(
                f"Encoder '{name}' requires variable-input constructor "
                f"setting(s) not accepted by its implementation: {missing_text}"
            )
        extra_kwargs.update(contract_kwargs)
    encoder = encoder_cls(output_variant=output_variant, **extra_kwargs)

    # Drift guard: the static patch_size declared on @register_encoder is read
    # (without loading the model) to resolve the dense cache key. Assert it still
    # equals the loaded model's runtime patch_size so the static metadata can never
    # silently diverge from the architecture and corrupt that key.
    if info.get("patch_size") is not None:
        static_patch_size = resolve_patch_size(name, metadata=info)
        runtime_patch_size = encoder.patch_size
        if tuple(runtime_patch_size) != static_patch_size:
            raise ValueError(
                f"Encoder '{name}' declares a static patch_size {static_patch_size} "
                f"(registry metadata) but the loaded model reports "
                f"{tuple(runtime_patch_size)}. The static value seeds the dense cache "
                "key; fix the @register_encoder patch_size to match the architecture."
            )

    tile_encoder = None
    if resolved_level == "tile":
        transforms = encoder_input.get_transform(encoder)
    else:
        # Both "slide" and "patient" declare tile_encoder for transform resolution.
        tile_enc_name = info["tile_encoder"]
        tile_enc_ov = info["tile_encoder_output_variant"]
        tile_enc_cls = encoder_registry.require(tile_enc_name)
        tile_ctor_params = inspect.signature(tile_enc_cls.__init__).parameters
        tile_kwargs: dict[str, Any] = {"output_variant": tile_enc_ov}
        if "allow_non_recommended_settings" in tile_ctor_params:
            tile_kwargs["allow_non_recommended_settings"] = allow_non_recommended_settings
        tile_contract_kwargs = encoder_input.construction_kwargs_for(tile_enc_name)
        if tile_contract_kwargs:
            missing_params = set(tile_contract_kwargs) - set(tile_ctor_params)
            if missing_params:
                missing_text = ", ".join(sorted(missing_params))
                raise ValueError(
                    f"Encoder '{tile_enc_name}' requires variable-input "
                    "constructor setting(s) not accepted by its implementation: "
                    f"{missing_text}"
                )
            tile_kwargs.update(tile_contract_kwargs)
        tile_encoder = tile_enc_cls(**tile_kwargs)
        transforms = encoder_input.get_transform(tile_encoder)

    target_device = batching.resolve_device(device, encoder.device)
    encoder.to(target_device)
    if tile_encoder is not None:
        tile_encoder.to(target_device)
        encoder.tile_encoder = tile_encoder
    plan = encoder_input.plan
    return LoadedModel(
        name=name,
        level=resolved_level,
        model=encoder,
        transforms=transforms,
        feature_dim=int(encoder.encode_dim),
        device=target_device,
        tile_feature_dim=int(tile_encoder.encode_dim) if tile_encoder is not None else None,
        declared_encoder_input_size_px=(
            int(plan.requested_tile_size_px)
            if isinstance(plan, PooledEncoderInputPlan)
            else None
        ),
    )


def _reconcile_embedding_process_list(
    *,
    model,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions,
    process_list_path,
    embeddable_slides,
    output_dir,
    embeddable_tiling_results=None,
):
    """Reconcile the process_list with the embeddings on disk once, at end of run.

    The incremental persist callback batches its process_list writes for the tile
    path, so the trailing partial batch is only persisted by this final full-CSV
    reconciliation. Every single-GPU embedding entry point must call it after its
    embed loop. Collecting artifacts from disk (rather than the callback's
    in-memory list) also covers resume-skipped slides. Returns the collected
    (tile, hierarchical, slide) artifact lists.
    """
    persist_tile_embeddings = embedding.should_persist_tile_embeddings(model, execution)
    persist_hierarchical_embeddings = hierarchical.is_hierarchical_preprocessing(preprocessing)
    include_slide_embeddings = model.level == "slide"
    include_tile_embeddings = persist_tile_embeddings and not persist_hierarchical_embeddings
    annotations = None
    if (
        include_tile_embeddings
        or include_slide_embeddings
        or persist_hierarchical_embeddings
    ) and embeddable_tiling_results is not None:
        # Re-read each class's namespaced tile-, slide-, or hierarchical-embedding artifact so the
        # final reconcile records the per-class feature path instead of collapsing every
        # annotation row onto the flat path. The default tissue-only path leaves annotations
        # None.
        annotations = [
            embedding.tiling_result_annotation(tiling_result)
            for tiling_result in embeddable_tiling_results
        ]
    tile_artifacts, hierarchical_artifacts, slide_artifacts = artifacts_collect.collect_pipeline_artifacts(
        embeddable_slides,
        output_dir=output_dir,
        output_format=execution.output_format,
        include_tile_embeddings=include_tile_embeddings,
        include_hierarchical_embeddings=persist_hierarchical_embeddings,
        include_slide_embeddings=include_slide_embeddings,
        annotations=annotations,
    )
    if process_list_path is not None and Path(process_list_path).is_file():
        persistence.update_process_list_after_embedding(
            process_list_path,
            successful_slides=embeddable_slides,
            persist_tile_embeddings=persist_tile_embeddings,
            persist_hierarchical_embeddings=persist_hierarchical_embeddings,
            include_slide_embeddings=include_slide_embeddings,
            encoder_name=model.name,
            output_variant=process_list.resolved_process_list_output_variant(model),
            tile_artifacts=tile_artifacts,
            hierarchical_artifacts=hierarchical_artifacts,
            slide_artifacts=slide_artifacts,
        )
    return tile_artifacts, hierarchical_artifacts, slide_artifacts


def embed_slides(
    model,
    slides,
    *,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions,
) -> list[EmbeddedSlide]:
    slide_records = [manifest.coerce_slide_spec(slide) for slide in slides]
    if not slide_records:
        raise ValueError("At least one slide is required")
    if execution.resolved_num_gpus() > 1:
        distributed_stage.validate_multi_gpu_execution(model, execution)
    emit_progress(
        "run.started",
        model_name=model.name,
        level=model.level,
        device_mode=slide_encode.describe_device_mode(model, execution),
        slide_count=len(slide_records),
        output_dir=str(execution.output_dir or ""),
    )
    if execution.output_dir is not None:
        out = Path(execution.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        distributed_stage.write_embedding_request(model, preprocessing, execution, out)
    with tiling_pipeline.embedding_work_dir(execution.output_dir) as work_dir:
        try:
            emit_progress("tiling.started", slide_count=len(slide_records))
            prepared_slides, tiling_results, process_list_path = tiling_pipeline.prepare_tiled_slides(
                slide_records,
                preprocessing,
                output_dir=work_dir,
                num_workers=execution.resolved_num_preprocessing_workers(),
            )
            process_list.emit_tiling_summary(
                process_list_path,
                expected_total=len(slide_records),
                successful_slides=prepared_slides,
                tiling_results=tiling_results,
            )
            embeddable_slides, embeddable_tiling_results, zero_tile_pairs = process_list.partition_slides_by_tile_count(
                prepared_slides,
                tiling_results,
            )
            cpu_budget.log_on_the_fly_worker_override_once(
                preprocessing,
                execution,
                embeddable_tiling_results,
            )
            process_list.write_zero_tile_embedding_sidecars(
                zero_tile_pairs,
                model=model,
                preprocessing=preprocessing,
                execution=execution,
            )
            emit_progress("embedding.started", slide_count=len(embeddable_slides))
            if execution.resolved_num_gpus() > 1 and len(embeddable_slides) > 1:
                emit_progress(
                    "embedding.assignment.started",
                    slide_count=len(embeddable_slides),
                    num_gpus=execution.resolved_num_gpus(),
                )
                emit_progress(
                    "embedding.assignment.finished",
                    slide_count=len(embeddable_slides),
                    num_gpus=execution.resolved_num_gpus(),
                )
            local_persist_callback = None
            if execution.output_dir is not None and execution.resolved_num_gpus() <= 1:
                local_persist_callback, _, _ = persist_callbacks.build_incremental_persist_callback(
                    model=model,
                    preprocessing=preprocessing,
                    execution=execution,
                    process_list_path=process_list_path,
                )
            embedded_slides = _select_embedding_path(
                model=model,
                slide_records=embeddable_slides,
                tiling_results=embeddable_tiling_results,
                preprocessing=preprocessing,
                execution=execution,
                work_dir=work_dir,
                on_embedded_slide=local_persist_callback,
            )
            if execution.output_dir is not None and execution.resolved_num_gpus() > 1:
                tile_artifacts: list[TileEmbeddingArtifact] = []
                hierarchical_artifacts: list[HierarchicalEmbeddingArtifact] = []
                slide_artifacts: list[SlideEmbeddingArtifact] = []
                for embedded_slide, tiling_result in zip(embedded_slides, embeddable_tiling_results):
                    tile_artifact, slide_artifact = embedding_persist.persist_embedded_slide(
                        model,
                        embedded_slide,
                        tiling_result,
                        preprocessing=preprocessing,
                        execution=execution,
                    )
                    if isinstance(tile_artifact, HierarchicalEmbeddingArtifact):
                        hierarchical_artifacts.append(tile_artifact)
                    elif tile_artifact is not None:
                        tile_artifacts.append(tile_artifact)
                    if slide_artifact is not None:
                        slide_artifacts.append(slide_artifact)
                if process_list_path.is_file():
                    persist_tile_embeddings = embedding.should_persist_tile_embeddings(model, execution)
                    persist_hierarchical_embeddings = hierarchical.is_hierarchical_preprocessing(preprocessing)
                    include_slide_embeddings = model.level == "slide"
                    persistence.update_process_list_after_embedding(
                        process_list_path,
                        successful_slides=embeddable_slides,
                        persist_tile_embeddings=persist_tile_embeddings,
                        persist_hierarchical_embeddings=persist_hierarchical_embeddings,
                        include_slide_embeddings=include_slide_embeddings,
                        encoder_name=model.name,
                        output_variant=process_list.resolved_process_list_output_variant(model),
                        tile_artifacts=tile_artifacts,
                        hierarchical_artifacts=hierarchical_artifacts,
                        slide_artifacts=slide_artifacts,
                    )
            elif execution.output_dir is not None:
                # Single-GPU: the incremental callback persisted the embeddings but
                # batches its process_list writes, so reconcile the full CSV once at
                # the end (covers the trailing partial batch on a clean run).
                _reconcile_embedding_process_list(
                    model=model,
                    preprocessing=preprocessing,
                    execution=execution,
                    process_list_path=process_list_path,
                    embeddable_slides=embeddable_slides,
                    output_dir=Path(execution.output_dir),
                    embeddable_tiling_results=embeddable_tiling_results,
                )
            emit_progress(
                "embedding.finished",
                slide_count=len(embeddable_slides),
                slides_completed=len(embedded_slides),
                tile_artifacts=0,
                slide_artifacts=sum(1 for slide in embedded_slides if slide.slide_embedding is not None),
            )
            emit_progress(
                "run.finished",
                output_dir=str(work_dir),
                logs_dir=str(work_dir / "logs"),
            )
            return embedded_slides
        except Exception as exc:
            emit_progress("run.failed", stage="embedding", error=str(exc))
            raise


def embed_patients(
    model,
    slides,
    *,
    patient_id_map: dict[str, str] | None = None,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions,
) -> list[EmbeddedPatient]:
    """Tile slides and aggregate them into patient-level embeddings in memory.

    For each slide the tile encoder and slide encoder are run to produce a
    slide-level embedding.  Once all slides have been processed the slide
    embeddings are grouped by ``patient_id`` and passed to the model's
    ``encode_patient`` method.

    Args:
        model: A patient-level ``Model`` instance (e.g. ``moozy``).
        slides: Slides to process.
        patient_id_map: Optional explicit ``{sample_id: patient_id}`` mapping.
            When omitted, ``patient_id`` is looked up from each slide dict /
            object attribute; slides without any ``patient_id`` are each
            treated as their own patient.
        preprocessing: Tiling and preprocessing configuration.
        execution: Execution options (batch size, workers, etc.).

    Returns:
        One :class:`~slide2vec.api.EmbeddedPatient` per unique patient,
        ordered by first appearance.
    """
    if model.level != "patient":
        raise ValueError(
            f"embed_patients() requires a patient-level model, but '{model.name}' "
            f"has level='{model.level}'. Use embed_slides() for slide-level models."
        )
    patient_pipeline.reject_per_annotation_sampling(model, preprocessing)
    slide_records = [manifest.coerce_slide_spec(slide) for slide in slides]
    if not slide_records:
        raise ValueError("At least one slide is required")

    # Resolve patient_id mapping: explicit dict > slide-level attribute > identity.
    # Use slide_records for sample_id keys (already normalised by coerce_slide_spec)
    # but read patient_id from the original slide input (SlideSpec has no patient_id).
    if patient_id_map is None:
        patient_id_map = {}
        for s, sr in zip(slides, slide_records):
            if isinstance(s, dict) and "patient_id" in s:
                patient_id_map[sr.sample_id] = str(s["patient_id"])
            elif hasattr(s, "patient_id"):
                patient_id_map[sr.sample_id] = str(s.patient_id)

    emit_progress(
        "run.started",
        model_name=model.name,
        level=model.level,
        device_mode=slide_encode.describe_device_mode(model, execution),
        slide_count=len(slide_records),
        output_dir=str(execution.output_dir or ""),
    )
    with tiling_pipeline.embedding_work_dir(execution.output_dir) as work_dir:
        try:
            emit_progress("tiling.started", slide_count=len(slide_records))
            prepared_slides, tiling_results, process_list_path = tiling_pipeline.prepare_tiled_slides(
                slide_records,
                preprocessing,
                output_dir=work_dir,
                num_workers=execution.resolved_num_preprocessing_workers(),
            )
            process_list.emit_tiling_summary(
                process_list_path,
                expected_total=len(slide_records),
                successful_slides=prepared_slides,
                tiling_results=tiling_results,
            )
            embeddable_slides, embeddable_tiling_results, _ = process_list.partition_slides_by_tile_count(
                prepared_slides,
                tiling_results,
            )
            cpu_budget.log_on_the_fly_worker_override_once(
                preprocessing,
                execution,
                embeddable_tiling_results,
            )
            emit_progress("embedding.started", slide_count=len(embeddable_slides))
            # Encodes tiles through loaded.transforms below, so declare the requested
            # geometry here too rather than trusting the Model.* wrapper to have done it.
            model._declare_encoder_input(preprocessing, emit_run_info=False)
            loaded = model._load_backend()

            # Per-slide: tile encoding → slide encoding, accumulate for patient agg.
            # Ordered dict preserves first-appearance order of patients.
            patient_slide_embeddings: dict[str, list[tuple[str, torch.Tensor]]] = {}
            for slide, tiling_result in zip(embeddable_slides, embeddable_tiling_results):
                emit_progress(
                    "embedding.slide.started",
                    sample_id=slide.sample_id,
                    total_tiles=num_embedding_items(tiling_result, preprocessing),
                )
                tile_embeddings = embedding_pipeline.compute_tile_embeddings_for_slide(
                    loaded,
                    model,
                    slide,
                    tiling_result,
                    preprocessing=preprocessing,
                    execution=execution,
                )
                slide_emb = slide_encode.encode_slide_from_tiles(
                    loaded,
                    tile_embeddings,
                    tiling_result,
                    execution=execution,
                )
                patient_id = patient_id_map.get(slide.sample_id, slide.sample_id)
                patient_slide_embeddings.setdefault(patient_id, []).append(
                    (slide.sample_id, slide_emb)
                )
                emit_progress(
                    "embedding.slide.finished",
                    sample_id=slide.sample_id,
                    num_tiles=num_embedding_items(tiling_result, preprocessing),
                )

            # Patient aggregation.
            result: list[EmbeddedPatient] = []
            for patient_id, slide_embs_list in patient_slide_embeddings.items():
                stacked = torch.stack([emb for _, emb in slide_embs_list], dim=0).to(loaded.device)
                with torch.inference_mode():
                    patient_emb = loaded.model.encode_patient(stacked).detach().cpu()
                result.append(
                    EmbeddedPatient(
                        patient_id=patient_id,
                        patient_embedding=patient_emb,
                        slide_embeddings={sid: emb for sid, emb in slide_embs_list},
                    )
                )

            emit_progress(
                "embedding.finished",
                slide_count=len(embeddable_slides),
                slides_completed=len(embeddable_slides),
                tile_artifacts=0,
                slide_artifacts=0,
            )
            emit_progress(
                "run.finished",
                output_dir=str(work_dir),
                logs_dir=str(work_dir / "logs"),
            )
            return result
        except Exception as exc:
            emit_progress("run.failed", stage="embedding", error=str(exc))
            raise


def _select_embedding_path(
    *,
    model,
    slide_records: Sequence[SlideSpec],
    tiling_results,
    preprocessing: PreprocessingConfig,
    execution: ExecutionOptions,
    work_dir: Path,
    on_embedded_slide: Callable[[SlideSpec, Any, EmbeddedSlide], None] | None = None,
):
    if execution.resolved_num_gpus() > 1:
        if len(slide_records) == 1:
            return [
                distributed_stage.embed_single_slide_distributed(
                    model,
                    slide=slide_records[0],
                    tiling_result=tiling_results[0],
                    preprocessing=preprocessing,
                    execution=execution,
                    work_dir=work_dir,
                )
            ]
        return distributed_stage.embed_multi_slides_distributed(
            model,
            slide_records=slide_records,
            tiling_results=tiling_results,
            preprocessing=preprocessing,
            execution=execution,
            work_dir=work_dir,
        )
    return embedding_pipeline.compute_embedded_slides(
        model,
        slide_records,
        tiling_results,
        preprocessing=preprocessing,
        execution=execution,
        on_embedded_slide=on_embedded_slide,
    )


def embed_tiles(
    model,
    slides,
    tiling_results,
    *,
    execution: ExecutionOptions,
    preprocessing: PreprocessingConfig | None = None,
    on_slide_persisted: Callable[[TileEmbeddingArtifact | HierarchicalEmbeddingArtifact], None] | None = None,
) -> list[TileEmbeddingArtifact] | list[HierarchicalEmbeddingArtifact]:
    if execution.output_dir is None:
        raise ValueError("ExecutionOptions.output_dir is required to persist tile embeddings")

    slide_records = [manifest.coerce_slide_spec(slide) for slide in slides]
    resolved_tiling_results = manifest.normalize_tiling_results(tiling_results, slide_records)
    resolved_preprocessing = tiling_pipeline.resolve_model_preprocessing(model, preprocessing)
    # This route encodes tiles through loaded.transforms, so it declares its own
    # geometry rather than relying on a Model.* wrapper having done it. Declaring is
    # idempotent, so declaring in both places is intended.
    model._declare_encoder_input(resolved_preprocessing, emit_run_info=False)
    loaded = model._load_backend()
    compatibility = feature_identity.pooled_feature_identity(
        model,
        execution=execution,
        preprocessing=resolved_preprocessing,
        transform=feature_identity.transform_record(getattr(loaded, "transforms", None)),
    )
    hierarchical_mode = hierarchical.is_hierarchical_preprocessing(resolved_preprocessing)
    cpu_budget.log_on_the_fly_worker_override_once(
        resolved_preprocessing,
        execution,
        resolved_tiling_results,
    )
    artifacts: list[TileEmbeddingArtifact] | list[HierarchicalEmbeddingArtifact] = []
    for slide, tiling_result in zip(slide_records, resolved_tiling_results):
        if hierarchical_mode:
            features = embedding_pipeline.compute_hierarchical_embeddings_for_slide(
                loaded,
                slide,
                tiling_result,
                preprocessing=resolved_preprocessing,
                execution=execution,
            )
            artifact = embedding.write_hierarchical_embedding_artifact(
                slide.sample_id,
                features,
                execution=execution,
                metadata=embedding.build_hierarchical_embedding_metadata(
                    model,
                    tiling_result=tiling_result,
                    image_path=slide.image_path,
                    mask_path=slide.mask_path,
                    backend=tiling.resolve_slide_backend(resolved_preprocessing.tiling.backend, tiling_result),
                    preprocessing=resolved_preprocessing,
                    compatibility=compatibility,
                    encoder_input_size_px=getattr(loaded, "encoder_input_size_px", None),
                ),
                annotation=embedding.tiling_result_annotation(tiling_result),
            )
        else:
            features = embedding_pipeline.compute_tile_embeddings_for_slide(
                loaded,
                model,
                slide,
                tiling_result,
                preprocessing=resolved_preprocessing,
                execution=execution,
            )
            metadata = embedding.build_tile_embedding_metadata(
                model,
                tiling_result=tiling_result,
                image_path=slide.image_path,
                mask_path=slide.mask_path,
                tile_size_lv0=int(tiling_result.tile_size_lv0),
                backend=tiling.resolve_slide_backend(resolved_preprocessing.tiling.backend, tiling_result),
                compatibility=compatibility,
                encoder_input_size_px=getattr(loaded, "encoder_input_size_px", None),
            )
            artifact = embedding.write_tile_embedding_artifact(
                slide.sample_id,
                features,
                execution=execution,
                metadata=metadata,
                annotation=embedding.tiling_result_annotation(tiling_result),
            )
        artifacts.append(artifact)
        if on_slide_persisted is not None:
            on_slide_persisted(artifact)
    return artifacts


def aggregate_tiles(
    model,
    tile_artifacts: list[TileEmbeddingArtifact],
    *,
    execution: ExecutionOptions,
    preprocessing: PreprocessingConfig | None = None,
) -> list[SlideEmbeddingArtifact]:
    if execution.output_dir is None:
        raise ValueError("ExecutionOptions.output_dir is required to persist slide embeddings")

    # Aggregation only: already-computed tile features go into encode_slide, so no
    # tile transform is selected here and no geometry has to be declared.
    loaded = model._load_backend_without_transform()

    outputs: list[SlideEmbeddingArtifact] = []
    for artifact in tile_artifacts:
        metadata = artifact.metadata
        if not metadata.get("coordinates_npz_path") or not metadata.get("coordinates_meta_path"):
            raise ValueError(
                f"Tile artifact for {artifact.sample_id} is missing tiling metadata paths required for slide aggregation"
            )
        tiling_result = tiling.load_tiling_result_from_paths(
            Path(metadata["coordinates_npz_path"]),
            Path(metadata["coordinates_meta_path"]),
        )
        tile_features = load_array(artifact.path)
        if not torch.is_tensor(tile_features):
            tile_features = torch.as_tensor(tile_features)
        if execution.save_latents:
            slide_embedding, latents = slide_encode.encode_slide_with_latents_from_tiles(
                loaded,
                tile_features,
                tiling_result,
                execution=execution,
            )
        else:
            slide_embedding = slide_encode.encode_slide_from_tiles(
                loaded,
                tile_features,
                tiling_result,
                execution=execution,
            )
            latents = None
        # Aggregation encodes no tile: the tile geometry, transform and tile encoder code
        # are the ones recorded with the tile artifact.
        tile_identity = metadata.get("compatibility") or {}
        compatibility = {
            **feature_identity.pooled_feature_identity(model, execution=execution),
            **{
                field: tile_identity[field]
                for field in ("requested_tile_size_px", "encoder_input_size_px", "transform")
                if field in tile_identity
            },
        }
        # A slide run's tile sidecar records the tile encoder's code under `tile_encoder_code`.
        compatibility.pop("tile_encoder_code", None)
        tile_code = tile_identity.get("tile_encoder_code") or tile_identity.get("encoder_code")
        if tile_code is not None:
            compatibility["tile_encoder_code"] = tile_code
        slide_artifact = embedding.write_slide_embedding_artifact(
            artifact.sample_id,
            slide_embedding,
            execution=execution,
            metadata=embedding.build_slide_embedding_metadata(
                model,
                image_path=metadata["image_path"],
                tiling_result=tiling_result,
                compatibility=compatibility,
            ),
            latents=latents,
        )
        outputs.append(slide_artifact)
    return outputs


def run_pipeline(
    model,
    *,
    slides=None,
    manifest_path: str | Path | None = None,
    preprocessing: PreprocessingConfig | None = None,
    tiling_only: bool = False,
    execution: ExecutionOptions,
) -> RunResult:
    # Tiling does not use patient ids or the patient pipeline: only a run that
    # embeds patients needs them.
    embeds_patients = model.level == "patient" and not tiling_only
    if embeds_patients:
        patient_id_map = manifest.resolve_patient_id_map(slides=slides, manifest_path=manifest_path)
    else:
        patient_id_map = None
    slide_records = manifest.resolve_slides(slides=slides, manifest_path=manifest_path)
    if not slide_records:
        raise ValueError("At least one slide is required")
    if execution.output_dir is None:
        raise ValueError("ExecutionOptions.output_dir is required for Pipeline.run(...)")
    # `validate_multi_gpu_execution` validates the multi-GPU *embedding* setup
    # and touches `torch.cuda` in the parent process. A tiling-only run has no
    # embedding stage, so skip it: any GPU work during tiling (e.g. SAM2 mask
    # generation on cuda) runs inside the spawned tiling workers, which
    # initialize their own CUDA and do not depend on this parent-side check.
    # Initializing a CUDA context in the parent here only buys needless fork
    # risk for the downstream tiling pool with no benefit.
    if not tiling_only and execution.resolved_num_gpus() > 1:
        distributed_stage.validate_multi_gpu_execution(model, execution)

    resolved_preprocessing = tiling_pipeline.resolve_model_preprocessing(model, preprocessing)
    if embeds_patients:
        patient_pipeline.reject_per_annotation_sampling(model, resolved_preprocessing)
    output_dir = Path(execution.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    distributed_stage.write_embedding_request(model, resolved_preprocessing, execution, output_dir)
    emit_progress(
        "run.started",
        model_name=model.name,
        level=model.level,
        device_mode=slide_encode.describe_device_mode(model, execution),
        slide_count=len(slide_records),
        output_dir=str(output_dir),
    )
    try:
        emit_progress("tiling.started", slide_count=len(slide_records))
        successful_slides, tiling_results, process_list_path = tiling_pipeline.prepare_tiled_slides(
            slide_records,
            resolved_preprocessing,
            output_dir=output_dir,
            num_workers=execution.resolved_num_preprocessing_workers(),
        )
        process_list.emit_tiling_summary(
            process_list_path,
            expected_total=len(slide_records),
            successful_slides=successful_slides,
            tiling_results=tiling_results,
        )
        embeddable_slides, embeddable_tiling_results, zero_tile_pairs = process_list.partition_slides_by_tile_count(
            successful_slides,
            tiling_results,
        )
        cpu_budget.log_on_the_fly_worker_override_once(
            resolved_preprocessing,
            execution,
            embeddable_tiling_results,
        )

        if tiling_only:
            emit_progress(
                "run.finished",
                output_dir=str(output_dir),
                logs_dir=str(output_dir / "logs"),
            )
            return RunResult(
                tile_artifacts=[],
                hierarchical_artifacts=[],
                slide_artifacts=[],
                process_list_path=process_list_path,
            )

        process_list.write_zero_tile_embedding_sidecars(
            zero_tile_pairs,
            model=model,
            preprocessing=resolved_preprocessing,
            execution=execution,
        )
        emit_progress("embedding.started", slide_count=len(embeddable_slides))

        if model.level == "patient":
            tile_artifacts, slide_artifacts, patient_artifacts = patient_pipeline.run_patient_pipeline(
                model,
                embeddable_slides=embeddable_slides,
                embeddable_tiling_results=embeddable_tiling_results,
                patient_id_map=patient_id_map,
                preprocessing=resolved_preprocessing,
                execution=execution,
                output_dir=output_dir,
            )
            emit_progress(
                "embedding.finished",
                slide_count=len(embeddable_slides),
                slides_completed=len(embeddable_slides),
                tile_artifacts=len(tile_artifacts),
                slide_artifacts=len(slide_artifacts),
            )
            emit_progress(
                "run.finished",
                output_dir=str(output_dir),
                logs_dir=str(output_dir / "logs"),
            )
            return RunResult(
                tile_artifacts=tile_artifacts,
                hierarchical_artifacts=[],
                slide_artifacts=slide_artifacts,
                patient_artifacts=patient_artifacts,
                process_list_path=process_list_path,
            )

        if execution.resolved_num_gpus() > 1:
            tile_artifacts, hierarchical_artifacts, slide_artifacts = artifacts_collect.collect_distributed_pipeline_artifacts(
                model=model,
                successful_slides=embeddable_slides,
                process_list_path=process_list_path,
                preprocessing=resolved_preprocessing,
                execution=execution,
                output_dir=output_dir,
                tiling_input_dir=output_dir,
            )
            emit_progress(
                "embedding.finished",
                slide_count=len(embeddable_slides),
                slides_completed=len(embeddable_slides),
                tile_artifacts=len(tile_artifacts) + len(hierarchical_artifacts),
                slide_artifacts=len(slide_artifacts),
            )
            emit_progress(
                "run.finished",
                output_dir=str(output_dir),
                logs_dir=str(output_dir / "logs"),
            )
            return RunResult(
                tile_artifacts=tile_artifacts,
                hierarchical_artifacts=hierarchical_artifacts,
                slide_artifacts=slide_artifacts,
                process_list_path=process_list_path,
            )

        persist_tile_embeddings = embedding.should_persist_tile_embeddings(model, execution)
        persist_hierarchical_embeddings = hierarchical.is_hierarchical_preprocessing(resolved_preprocessing)
        include_slide_embeddings = model.level == "slide"
        pending_slides, pending_tiling_results = persist_callbacks.pending_local_embedding_records(
            embeddable_slides,
            embeddable_tiling_results,
            process_list_path=process_list_path,
            output_dir=output_dir,
            output_format=execution.output_format,
            persist_tile_embeddings=persist_tile_embeddings,
            persist_hierarchical_embeddings=persist_hierarchical_embeddings,
            include_slide_embeddings=include_slide_embeddings,
            save_latents=embedding.should_persist_latents(model, execution),
            resume=resolved_preprocessing.resume,
            identity=feature_identity.pooled_feature_identity(
                model, execution=execution, preprocessing=resolved_preprocessing
            ),
            resolve_transform=feature_identity.deferred_transform_record(
                model, on_cpu_copy=False, preprocessing=resolved_preprocessing
            ),
        )
        skipped_slide_count = len(embeddable_slides) - len(pending_slides)
        if resolved_preprocessing.resume and skipped_slide_count > 0:
            emit_progress(
                "embedding.resume",
                total_slide_count=len(embeddable_slides),
                pending_slide_count=len(pending_slides),
                skipped_slide_count=skipped_slide_count,
            )
        local_persist_callback, _, _ = persist_callbacks.build_incremental_persist_callback(
            model=model,
            preprocessing=resolved_preprocessing,
            execution=execution,
            process_list_path=process_list_path,
        )
        if pending_slides:
            embedding_pipeline.compute_embedded_slides(
                model,
                pending_slides,
                pending_tiling_results,
                preprocessing=resolved_preprocessing,
                execution=execution,
                on_embedded_slide=local_persist_callback,
                collect_results=False,
            )
        tile_artifacts, hierarchical_artifacts, slide_artifacts = _reconcile_embedding_process_list(
            model=model,
            preprocessing=resolved_preprocessing,
            execution=execution,
            process_list_path=process_list_path,
            embeddable_slides=embeddable_slides,
            output_dir=output_dir,
            embeddable_tiling_results=embeddable_tiling_results,
        )
        emit_progress(
            "embedding.finished",
            slide_count=len(embeddable_slides),
            slides_completed=len(embeddable_slides),
            slides_skipped=skipped_slide_count,
            tile_artifacts=len(tile_artifacts) + len(hierarchical_artifacts),
            slide_artifacts=len(slide_artifacts),
        )
        emit_progress(
            "run.finished",
            output_dir=str(output_dir),
            logs_dir=str(output_dir / "logs"),
        )
        return RunResult(
            tile_artifacts=tile_artifacts,
            hierarchical_artifacts=hierarchical_artifacts,
            slide_artifacts=slide_artifacts,
            process_list_path=process_list_path,
        )
    except Exception as exc:
        emit_progress("run.failed", stage="pipeline", error=str(exc))
        raise


def run_pipeline_with_coordinates(
    model,
    *,
    coordinates_dir: str | Path,
    slides=None,
    preprocessing: PreprocessingConfig | None = None,
    execution: ExecutionOptions,
    on_slide_persisted: Callable[[TileEmbeddingArtifact | HierarchicalEmbeddingArtifact], None] | None = None,
) -> RunResult:
    if execution.output_dir is None:
        raise ValueError("ExecutionOptions.output_dir is required for Pipeline.run_with_coordinates(...)")
    if execution.resolved_num_gpus() > 1:
        distributed_stage.validate_multi_gpu_execution(model, execution)

    output_dir = Path(execution.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_preprocessing = tiling_pipeline.resolve_model_preprocessing(model, preprocessing)
    distributed_stage.write_embedding_request(model, resolved_preprocessing, execution, output_dir)
    if slides is None:
        slide_records, tiling_results = manifest.load_successful_tiled_slides(coordinates_dir)
    else:
        requested_ids = {slide.sample_id: slide for slide in [manifest.coerce_slide_spec(slide) for slide in slides]}
        available_slides, tiling_results = manifest.load_successful_tiled_slides(
            coordinates_dir, sample_ids=list(requested_ids)
        )
        slide_records = [requested_ids[slide.sample_id] for slide in available_slides]
    process_list_path = Path(coordinates_dir) / "process_list.csv"
    emit_progress(
        "run.started",
        model_name=model.name,
        level=model.level,
        device_mode=slide_encode.describe_device_mode(model, execution),
        slide_count=len(slide_records),
        output_dir=str(output_dir),
    )
    try:
        embeddable_slides, embeddable_tiling_results, zero_tile_pairs = process_list.partition_slides_by_tile_count(
            slide_records,
            tiling_results,
        )
        cpu_budget.log_on_the_fly_worker_override_once(
            resolved_preprocessing,
            execution,
            embeddable_tiling_results,
        )
        process_list.write_zero_tile_embedding_sidecars(
            zero_tile_pairs,
            model=model,
            preprocessing=resolved_preprocessing,
            execution=execution,
        )
        emit_progress("embedding.started", slide_count=len(embeddable_slides))
        if execution.resolved_num_gpus() > 1:
            tile_artifacts, hierarchical_artifacts, slide_artifacts = artifacts_collect.collect_distributed_pipeline_artifacts(
                model=model,
                successful_slides=embeddable_slides,
                process_list_path=process_list_path,
                preprocessing=resolved_preprocessing,
                execution=execution,
                output_dir=output_dir,
                tiling_input_dir=Path(coordinates_dir),
                on_slide_persisted=on_slide_persisted,
            )
        else:
            local_persist_callback, _, _ = persist_callbacks.build_incremental_persist_callback(
                model=model,
                preprocessing=resolved_preprocessing,
                execution=execution,
                process_list_path=process_list_path,
                on_artifact=on_slide_persisted,
            )
            embedding_pipeline.compute_embedded_slides(
                model,
                embeddable_slides,
                embeddable_tiling_results,
                preprocessing=resolved_preprocessing,
                execution=execution,
                on_embedded_slide=local_persist_callback,
                collect_results=False,
            )
            tile_artifacts, hierarchical_artifacts, slide_artifacts = _reconcile_embedding_process_list(
                model=model,
                preprocessing=resolved_preprocessing,
                execution=execution,
                process_list_path=process_list_path,
                embeddable_slides=embeddable_slides,
                output_dir=output_dir,
                embeddable_tiling_results=embeddable_tiling_results,
            )
        emit_progress(
            "embedding.finished",
            slide_count=len(embeddable_slides),
            slides_completed=len(embeddable_slides),
            tile_artifacts=len(tile_artifacts) + len(hierarchical_artifacts),
            slide_artifacts=len(slide_artifacts),
        )
        emit_progress(
            "run.finished",
            output_dir=str(output_dir),
            logs_dir=str(output_dir / "logs"),
        )
        return RunResult(
            tile_artifacts=tile_artifacts,
            hierarchical_artifacts=hierarchical_artifacts,
            slide_artifacts=slide_artifacts,
            process_list_path=process_list_path,
        )
    except Exception as exc:
        emit_progress("run.failed", stage="pipeline", error=str(exc))
        raise
