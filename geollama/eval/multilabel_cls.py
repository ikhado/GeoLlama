from geollama.eval.model_loader import load_pretrained_model
from geollama.eval.evaluator import LLamaVEvaluator
import argparse


def main(args):
    # Load the model
    model_components = load_pretrained_model(
        model_path=args.model_path,
        device="cuda",
        load_8bit=False,  # Set to True if you want to use 8-bit quantization
        load_4bit=False,  # Set to True if you want to use 4-bit quantization
    )

    # Create evaluator
    evaluator = LLamaVEvaluator(
        model=model_components["model"],
        tokenizer=model_components["tokenizer"],
        image_processor=model_components["image_processor"],
        device=model_components["device"]
    )

    # Now you can use the evaluator as shown in the previous example
    # ... evaluation code ...


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--image_folder", type=str, default="")
    parser.add_argument("--question-_ile", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers_file", type=str, default="answer.jsonl")
    parser.add_argument("--conv_mode", type=str, default="llava_v1")
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    main(args)
