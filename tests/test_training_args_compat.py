from __future__ import annotations

from transformers import HfArgumentParser

from src.psilora_training_args import (
    PSILoRASeq2SeqTrainingArguments,
    PSILoRATrainingArguments,
)


def test_psilora_training_args_accept_overwrite_output_dir_flag() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=["--output_dir", "/tmp/psilora-test", "--overwrite_output_dir"]
    )

    assert args.overwrite_output_dir is True


def test_psilora_seq2seq_training_args_accept_overwrite_output_dir_flag() -> None:
    parser = HfArgumentParser((PSILoRASeq2SeqTrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=["--output_dir", "/tmp/psilora-test", "--overwrite_output_dir"]
    )

    assert args.overwrite_output_dir is True
