import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np


def get_args_parser(add_help: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("slide2vec.distributed.direct_embed_worker", add_help=add_help)
    parser.add_argument("--output-dir", required=True, help="Embedding work directory containing tiled slide outputs")
    parser.add_argument("--request-path", required=True, help="JSON request file produced by the parent process")
    return parser


def main(argv=None) -> int:
    import torch

    import slide2vec.distributed as distributed
    from slide2vec.api import Model
    from slide2vec.distributed.worker_entry import load_backend_in_turn
    from slide2vec.runtime.embedding_pipeline import (
        compute_embedded_slides,
        compute_hierarchical_embedding_shard_for_slide,
        compute_tile_embeddings_for_slide,
    )
    from slide2vec.runtime.hierarchical import (
        build_hierarchical_index,
        is_hierarchical_preprocessing,
        resolve_hierarchical_geometry,
    )
    from slide2vec.progress import JsonlProgressReporter, activate_progress_reporter
    from slide2vec.runtime.serialization import deserialize_execution, deserialize_preprocessing

    parser = get_args_parser(add_help=True)
    args = parser.parse_args(argv)
    request = json.loads(Path(args.request_path).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    coordination_dir = Path(request["coordination_dir"])

    # Reads the torchrun-exported rank/world-size; no NCCL process group (issue #219).
    distributed.enable(overwrite=True)
    global_rank = distributed.get_global_rank()
    world_size = distributed.get_global_size()
    local_rank = distributed.get_local_rank()

    model_spec = dict(request["model"])
    model = Model.from_preset(
        model_spec["name"],
        device=f"cuda:{distributed.get_device_ordinal()}",
        output_variant=model_spec.get("output_variant"),
        allow_non_recommended_settings=bool(model_spec["allow_non_recommended_settings"]),
    )
    preprocessing = deserialize_preprocessing(request["preprocessing"])
    execution = deserialize_execution(request["execution"])
    model._declare_encoder_input(preprocessing, emit_run_info=False)
    from slide2vec.runtime.distributed import (
        decode_work_unit,
        encode_work_unit,
        work_unit_shard_stem,
    )
    from slide2vec.runtime.embedding import tiling_result_annotation
    from slide2vec.runtime.feature_identity import transform_record
    from slide2vec.runtime.manifest import load_successful_tiled_slides

    # Load only this rank's units: the parent already handled the zero-tile rows.
    if request["strategy"] == "tile_shard":
        work_units = [request["work_unit"]]
    else:
        work_units = list(request.get("assignments", {}).get(str(global_rank), []))
    slide_records, tiling_results = load_successful_tiled_slides(output_dir, work_units=work_units)
    # Key by the composite (sample_id, annotation) work unit so a multi-class slide's sibling
    # classes never overwrite each other; flat units collapse to the bare sample_id key.
    paired_by_unit = {
        encode_work_unit(slide.sample_id, tiling_result_annotation(tiling_result)): (slide, tiling_result)
        for slide, tiling_result in zip(slide_records, tiling_results)
    }
    progress_events_path = request.get("progress_events_path")
    reporter = (
        JsonlProgressReporter(
            progress_events_path,
            rank=global_rank,
            progress_label=f"cuda:{local_rank}",
            min_interval_s=1.0,
        )
        if progress_events_path
        else None
    )
    context = activate_progress_reporter(reporter) if reporter is not None else nullcontext()

    with context:
        if request["strategy"] == "tile_shard":
            work_unit = request["work_unit"]
            shard_stem = work_unit_shard_stem(*decode_work_unit(work_unit))
            slide, tiling_result = paired_by_unit[work_unit]
            loaded = load_backend_in_turn(model)
            # The parent writes the sidecar without loading the encoder; hand it the record.
            transform = transform_record(getattr(loaded, "transforms", None))
            if is_hierarchical_preprocessing(preprocessing):
                geometry = resolve_hierarchical_geometry(preprocessing, tiling_result)
                index = build_hierarchical_index(
                    tiling_result,
                    region_tile_multiple=int(preprocessing.region_tile_multiple),
                    tile_size_lv0=int(geometry["tile_size_lv0"]),
                )
                flat_indices = np.array_split(index.flat_index, world_size)[global_rank]
                shard_indices, tile_embeddings = compute_hierarchical_embedding_shard_for_slide(
                    loaded,
                    slide,
                    tiling_result,
                    preprocessing=preprocessing,
                    execution=execution,
                    flat_indices=flat_indices,
                )
                payload = {
                    "flat_index": torch.as_tensor(shard_indices, dtype=torch.long),
                    "tile_embeddings": tile_embeddings.detach().cpu() if torch.is_tensor(tile_embeddings) else torch.as_tensor(tile_embeddings),
                    "encoder_input_size_px": getattr(loaded, "encoder_input_size_px", None),
                    "transform": transform,
                }
                torch.save(payload, coordination_dir / f"{shard_stem}.hier.rank{global_rank}.pt")
            else:
                num_tiles = len(tiling_result.x)
                tile_indices = np.array_split(np.arange(num_tiles, dtype=np.int64), world_size)[global_rank]
                tile_embeddings = compute_tile_embeddings_for_slide(
                    loaded,
                    model,
                    slide,
                    tiling_result,
                    preprocessing=preprocessing,
                    execution=execution,
                    tile_indices=tile_indices,
                )
                payload = {
                    "tile_index": torch.as_tensor(tile_indices, dtype=torch.long),
                    "tile_embeddings": tile_embeddings.detach().cpu() if torch.is_tensor(tile_embeddings) else torch.as_tensor(tile_embeddings),
                    "encoder_input_size_px": getattr(loaded, "encoder_input_size_px", None),
                    "transform": transform,
                }
                torch.save(payload, coordination_dir / f"{shard_stem}.tiles.rank{global_rank}.pt")
            return 0

        if not work_units:
            return 0
        assigned_slides = [paired_by_unit[unit_key][0] for unit_key in work_units]
        assigned_tiling_results = [paired_by_unit[unit_key][1] for unit_key in work_units]

        def _persist_embedded_slide(slide, tiling_result, embedded_slide) -> None:
            payload = {
                "tile_embeddings": _to_cpu_payload(embedded_slide.tile_embeddings),
                "slide_embedding": _to_cpu_payload(embedded_slide.slide_embedding),
                "latents": _to_cpu_payload(embedded_slide.latents),
                "encoder_input_size_px": embedded_slide.encoder_input_size_px,
                "transform": embedded_slide.transform,
            }
            # Stem by (sample_id, annotation) so two classes of one slide never overwrite each
            # other; flat units keep the bare-sample_id filename for backward compatibility.
            stem = work_unit_shard_stem(
                embedded_slide.sample_id, tiling_result_annotation(tiling_result)
            )
            torch.save(payload, coordination_dir / f"{stem}.embedded.pt")

        # Under the contract declared above, so compute_embedded_slides reuses this backend.
        load_backend_in_turn(model)
        compute_embedded_slides(
            model,
            assigned_slides,
            assigned_tiling_results,
            preprocessing=preprocessing,
            execution=execution,
            on_embedded_slide=_persist_embedded_slide,
            collect_results=False,
        )
        return 0


def _to_cpu_payload(value):
    import torch
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu()
    return torch.as_tensor(value)


if __name__ == "__main__":
    raise SystemExit(main())
