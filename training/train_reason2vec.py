"""Reason2Vec training entry point (ReasonEmbed / FlagEmbedding arguments; Reason2Vec settings come from environment variables,
see scripts/train_reason2vec_4b.sh and the README)."""
from transformers import HfArgumentParser
from FlagEmbedding.finetune.embedder.decoder_only.base import DecoderOnlyEmbedderModelArguments

from arguments import DynQRIDecoderOnlyEmbedderDataArguments, DynQRIDecoderOnlyEmbedderTrainingArguments
from reason2vec_runner import Reason2VecRunner


def main():
    parser = HfArgumentParser((
        DecoderOnlyEmbedderModelArguments,
        DynQRIDecoderOnlyEmbedderDataArguments,
        DynQRIDecoderOnlyEmbedderTrainingArguments
    ))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    runner = Reason2VecRunner(model_args=model_args, data_args=data_args, training_args=training_args)
    runner.run()


if __name__ == "__main__":
    main()
