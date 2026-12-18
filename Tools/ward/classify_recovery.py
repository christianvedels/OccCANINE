"""Run a pinned OccCANINE checkpoint on the private Ward recovery candidate text."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path

import pandas as pd

from .io import config_from, database, load_lookup, write_json
from .recovery import PAIR_KEY
from .selection import attach_song_scores


MODEL = "Christianvedel/OccCANINE_OCC1950"
# Each pinned checkpoint must reproduce its codes for blacksmith, bookkeeper, coal miner and farm laborer.
MODELS = {
    "occ1950": {"repo": MODEL, "system": "OCC1950", "controls": [["501"], ["310"], ["650"], ["820"]]},
    "hisco": {"repo": "Christianvedel/OccCANINE_s2s_mix", "system": "hisco",
              "controls": [["83110"], ["33110"], ["71105"], ["99910"]]},
}
CHUNK_SIZE = 512


def candidate_texts(config, harvest):
    frames = []
    for year in (1900, 1910):
        if not (harvest / f"texts-{year}.json").is_file():
            raise FileNotFoundError(f"Missing completed text audit for {year}.")
        frame = pd.read_parquet(harvest / f"texts-{year}.parquet")
        frames.append(frame.loc[frame.preferred_repair & frame.has_usable_source_text])

    with database(config) as db:
        # Count matches before joining back to all sons who share a father.
        frame = db.execute("""
            WITH candidates AS (
                SELECT * FROM read_parquet(?) WHERE repair_year=1920 AND preferred_repair
            ), raw AS (
                SELECT histid AS repair_histid, raw_age, raw_sex, raw_occ1950, occstr, source_row
                FROM read_parquet(?) WHERE histid IN (SELECT DISTINCT repair_histid FROM candidates)
                QUALIFY count(*) OVER (PARTITION BY histid)=1
            )
            SELECT candidates.*, raw.* EXCLUDE (repair_histid)
            FROM candidates JOIN raw USING (repair_histid)
            WHERE raw_age=repair_age AND raw_sex=1 AND length(trim(occstr))>0
        """, [str(harvest / "candidates.parquet"),
              str(config["workspace"] / "derived/raw/1920.parquet")]).df()
    frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(PAIR_KEY).any() or result.occstr.isna().any():
        raise ValueError("Expected one text per pair and no missing text.")
    result["occstr"] = result.occstr.str.strip()
    return result


def predict_chunk(model, texts):
    import torch

    with torch.inference_mode():
        predictions = model.predict(
            texts.occstr.tolist(), lang="en", prediction_type="greedy",
            what="pred", order_invariant_conf=False,
        )
    expected_inputs = ("en[SEP]" + texts.model_input).tolist()
    if predictions.occ1.tolist() != expected_inputs:
        raise ValueError("Prediction inputs are misaligned.")
    code_columns = [column for column in predictions if column.startswith(f"{model.system}_")]
    codes = []
    for row in predictions[code_columns].itertuples(index=False, name=None):
        values = [str(value).strip() for value in row if pd.notna(value)]
        # histocc's greedy output can format absent code slots as the literal 'nan'.
        codes.append([value for value in values if value not in ("", "nan")])
    return pd.DataFrame({
        "text_id": texts.text_id.to_numpy(), "predicted_codes": codes,
        "sequence_confidence": predictions.conf.to_numpy(),
    })


def flag_single_codes(config, model, pairs):
    """Identify structurally usable proposals for review, without accepting them."""
    vocabulary = {int(code) for code in model.key.values() if str(code).isdecimal()}
    return_codes = pairs.predicted_codes.map(
        lambda codes: int(codes[0]) if len(codes) == 1 and codes[0].isdecimal() else None
    )
    pairs["proposed_occ1950"] = return_codes.where(return_codes.between(0, 970) &
                                                  return_codes.isin(vocabulary)).astype("Int64")
    trial = pairs.loc[pairs.proposed_occ1950.notna()].copy()
    for role in ("pop1", "pop2"):
        select = trial.repair_role.eq(role)
        trial.loc[select, f"occ1950_{role}"] = trial.loc[select, "proposed_occ1950"]
    trial = attach_song_scores(trial, load_lookup(config, "occ1950_mc_xwalk_70"),
                               load_lookup(config, "region"), load_lookup(config, "songscore_recreate"),
                               fallback=False)
    scores = trial[["frlit_song_adj", "frlit_song_adj2"]].rename(
        columns={"frlit_song_adj": "score_if_pop1_repaired", "frlit_song_adj2": "score_if_pop2_repaired"}
    )
    pairs = pairs.join(scores)
    pairs["single_code_with_score"] = (
        (pairs.repair_role.eq("pop1") & pairs.score_if_pop1_repaired.notna())
        | (pairs.repair_role.eq("pop2") & pairs.score_if_pop2_repaired.notna())
    )
    return pairs


def load_model(output, model_manifest, source, model_name="occ1950"):
    """Load the pinned checkpoint offline, record its settings and reproduce the control codes."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from huggingface_hub import snapshot_download
    from histocc import OccCANINE
    import histocc

    spec = MODELS[model_name]
    if spec["repo"] not in model_manifest:
        raise ValueError(f"The model manifest does not pin {spec['repo']}.")
    cached = Path(snapshot_download(repo_id=spec["repo"], local_files_only=True)).name
    if cached != model_manifest[spec["repo"]]["revision"]:
        raise ValueError(f"The cached {spec['repo']} revision {cached} is not the pinned revision.")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    batch_size = 32 if device.startswith("cuda") else 16
    if device.startswith("cuda"):
        free, total = torch.cuda.mem_get_info()
        if free < 3 * 1024**3:
            raise RuntimeError("Not enough free GPU memory for the classification batch.")
        torch.cuda.set_per_process_memory_fraction(min(0.09, (free - 1024**3) / total))
    torch.set_num_threads(8)
    model = OccCANINE(name=spec["repo"].split("/")[1], system=spec["system"], device=device,
                      batch_size=batch_size, verbose=False, hf=True)
    settings = {
        "model": spec["repo"], "revision": cached, "model_manifest": model_manifest,
        "histocc_source": histocc.__file__,
        "versions": {name: version(name) for name in
                     ("torch", "transformers", "huggingface_hub", "safetensors", "pandas", "pyarrow")},
        "device": device, "batch_size": batch_size, "decode": "greedy", "language": "en",
        "order_invariant_conf": False, "input_length": model.max_seq_len, "harvest": str(source),
    }
    write_json(output / "settings.json", settings)
    synthetic = pd.DataFrame({"occstr": ["blacksmith", "bookkeeper", "coal miner", "farm laborer"],
                              "text_id": [-4, -3, -2, -1]})
    synthetic["model_input"] = model._prep_str(synthetic.occstr.tolist())
    control = predict_chunk(model, synthetic)
    if control.predicted_codes.tolist() != spec["controls"]:
        raise ValueError("The pinned model did not reproduce the synthetic control codes.")
    control.to_parquet(output / "synthetic_check.parquet", index=False)
    return model, batch_size


def run(config, harvest, output, model_manifest):
    def status(state, **fields):
        report = {"state": state, "updated": datetime.now(timezone.utc).isoformat(), **fields}
        write_json(output / "status.json", report)
        print(json.dumps(report), flush=True)

    status("preparing")
    model, batch_size = load_model(output, model_manifest, harvest)
    pairs = candidate_texts(config, harvest)
    pairs["model_input"] = model._prep_str(pairs.occstr.tolist())
    texts = (pairs.loc[pairs.model_input.str.strip().ne(""), ["occstr", "model_input"]]
             .sort_values(["model_input", "occstr"], kind="stable")
             .drop_duplicates("model_input").reset_index(drop=True))
    texts["text_id"] = texts.index + 1
    pairs = pairs.merge(texts[["model_input", "text_id"]], on="model_input", validate="m:1")
    if len(texts) < batch_size:
        raise ValueError("The candidate text file is unexpectedly small.")
    texts.to_parquet(output / "unique_inputs.parquet", index=False)
    pairs.drop(columns="model_input").to_parquet(output / "candidate_inputs.parquet", index=False)
    pilot = predict_chunk(model, texts.iloc[:batch_size])
    if not pilot.predicted_codes.map(bool).any():
        raise ValueError("The first real batch contains no decoded codes.")

    chunks = output / "chunks"
    chunks.mkdir()
    pilot.to_parquet(chunks / "000000.parquet", index=False)
    status("pilot_complete", pairs=len(pairs), unique_inputs=len(texts), predicted=len(pilot))
    for start in range(batch_size, len(texts), CHUNK_SIZE):
        batch = predict_chunk(model, texts.iloc[start:start + CHUNK_SIZE])
        batch.to_parquet(chunks / f"{start:06}.parquet", index=False)
        status("predicting", pairs=len(pairs), unique_inputs=len(texts), predicted=start + len(batch))

    predictions = pd.concat([pd.read_parquet(path) for path in sorted(chunks.glob("*.parquet"))],
                            ignore_index=True)
    if not predictions.text_id.equals(texts.text_id):
        raise ValueError("Predictions do not cover the full list of unique inputs.")
    predictions.to_parquet(output / "predictions.parquet", index=False)
    pairs = pairs.drop(columns="model_input").merge(predictions, on="text_id", validate="m:1")
    pairs = flag_single_codes(config, model, pairs)
    pairs.to_parquet(output / "candidate_predictions.parquet", index=False)
    summary = {}
    for year, rows in pairs.groupby("repair_year"):
        summary[int(year)] = {
            "pairs": len(rows), "compound": int(rows.predicted_codes.map(len).gt(1).sum()),
            "no_prediction": int(rows.predicted_codes.map(len).eq(0).sum()),
            "single_valid_code": int(rows.proposed_occ1950.notna().sum()),
            "single_valid_code_with_ward_score": int(rows.single_code_with_score.sum()),
        }
    status("complete", unique_inputs=len(texts), pairs=len(pairs), by_year=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Tools/ward/server.json")
    parser.add_argument("--harvest", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.model_manifest.read_text())
    try:
        run(config_from(args.config), args.harvest, args.output, manifest)
    except Exception as exc:
        state_path = args.output / "status.json"
        prior = json.loads(state_path.read_text()) if state_path.is_file() else {}
        write_json(state_path, {**prior, "last_state": prior.get("state"), "state": "failed",
                                "error_type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
