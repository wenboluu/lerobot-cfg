#!/usr/bin/env python
"""
Standalone script to check token correspondence from saved PI05 prompt+state files.

Reads prompt_state_tokens_full_sample_*.json and prompt_state_text_sample_*.txt from a
directory (e.g. an output dir from test_pi05_cfg_attention_mask.py after it had saved
prompt+state), then:
  - Decodes each token ID to its string piece (position -> token_id -> decoded_piece).
  - Decodes the full token sequence to text.
  - Re-encodes the saved text and compares with saved token IDs (roundtrip check).

Writes into the same directory:
  - prompt_state_tokens_correspondence_sample_<i>.txt
  - prompt_state_tokens_decoded_full_sample_<i>.txt
  - prompt_state_tokens_roundtrip_sample_<i>.txt

Usage:
  python scripts/check_pi05_token_correspondence.py <dir>
  python scripts/check_pi05_token_correspondence.py outputs/train/2026-02-25/19-05-46_pi05
"""

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TOKENIZER_NAME = "google/paligemma-3b-pt-224"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check PI05 token correspondence from saved prompt/token files.")
    parser.add_argument(
        "dir",
        type=Path,
        help="Directory containing prompt_state_tokens_full_sample_*.json and prompt_state_text_sample_*.txt (e.g. outputs/train/.../pi05)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=TOKENIZER_NAME,
        help="Tokenizer name or path",
    )
    args = parser.parse_args()
    out_dir = args.dir.resolve()
    if not out_dir.is_dir():
        raise SystemExit(f"Not a directory: {out_dir}")

    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("transformers is required: pip install transformers")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    sample_idx = 0
    while True:
        tokens_path = out_dir / f"prompt_state_tokens_full_sample_{sample_idx}.json"
        text_path = out_dir / f"prompt_state_text_sample_{sample_idx}.txt"
        if not tokens_path.exists():
            break
        with open(tokens_path) as f:
            token_ids = json.load(f)
        text = text_path.read_text() if text_path.exists() else ""

        # 1) Token ID -> decoded piece per position
        lines = ["position\ttoken_id\tdecoded_piece", "-" * 60]
        for pos, tid in enumerate(token_ids):
            piece = tokenizer.convert_ids_to_tokens([tid])
            piece_str = piece[0] if piece else ""
            lines.append(f"{pos}\t{tid}\t{repr(piece_str)}")
        (out_dir / f"prompt_state_tokens_correspondence_sample_{sample_idx}.txt").write_text("\n".join(lines))

        # 2) Full decode of the sequence
        decoded_full = tokenizer.decode(token_ids, skip_special_tokens=False)
        (out_dir / f"prompt_state_tokens_decoded_full_sample_{sample_idx}.txt").write_text(decoded_full)

        # 3) Re-encode text and compare with saved token IDs
        max_len = len(token_ids)
        enc = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            max_length=max_len,
            truncation=True,
        )
        encoded_ids = enc.input_ids[0].tolist()
        roundtrip_lines = [
            "Re-encode comparison (saved tokens vs encoding the saved text again).",
            "position\tsaved_id\tencoded_id\tmatch\tsaved_piece\tencoded_piece",
            "-" * 80,
        ]
        all_match = True
        for pos in range(max_len):
            saved_id = token_ids[pos]
            enc_id = encoded_ids[pos] if pos < len(encoded_ids) else tokenizer.pad_token_id or 0
            match = saved_id == enc_id
            if not match:
                all_match = False
            saved_piece = tokenizer.convert_ids_to_tokens([saved_id])[0] if saved_id is not None else ""
            enc_piece = tokenizer.convert_ids_to_tokens([enc_id])[0] if enc_id is not None else ""
            roundtrip_lines.append(
                f"{pos}\t{saved_id}\t{enc_id}\t{match}\t{repr(saved_piece)}\t{repr(enc_piece)}"
            )
        roundtrip_lines.append("-" * 80)
        roundtrip_lines.append(f"All positions match: {all_match}")
        (out_dir / f"prompt_state_tokens_roundtrip_sample_{sample_idx}.txt").write_text("\n".join(roundtrip_lines))

        logger.info("Saved token correspondence and roundtrip for sample %d (match=%s)", sample_idx, all_match)
        sample_idx += 1

    if sample_idx == 0:
        logger.warning("No prompt_state_tokens_full_sample_*.json found in %s", out_dir)
    else:
        logger.info("Done. Processed %d sample(s) in %s", sample_idx, out_dir)


if __name__ == "__main__":
    main()
