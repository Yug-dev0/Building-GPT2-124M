import argparse
from contextlib import nullcontext
import os
import sys
import torch
import torch.nn.functional as F
import tiktoken

# Allow running from repo root or src/gpt2_model/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from architecture import GPT2
from config import GPTConfig

torch.serialization.add_safe_globals([GPTConfig])

enc = tiktoken.get_encoding("gpt2")


def get_default_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(checkpoint_path, device):
    """Load a trained GPT-2 checkpoint from disk."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT2(checkpoint["config"])
    model.to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def generate_text(model, prompt, max_tokens=200, temperature=0.8, top_k=50, device="cpu"):
    """Autoregressively generate text from a prompt using top-k sampling."""
    model.eval()

    tokens = enc.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    prompt_len = x.size(1)

    sample_rng = torch.Generator(device=device)
    sample_rng.manual_seed(42)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda")
        else nullcontext()
    )

    with torch.no_grad():
        while x.size(1) < prompt_len + max_tokens:
            x_cond = x[:, -model.config.block_size:]
            with autocast_ctx:
                logits, _ = model(x_cond)

            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            k = min(top_k, probs.size(-1))
            topk_probs, topk_indices = torch.topk(probs, k, dim=-1)

            idx_next = torch.gather(
                topk_indices,
                -1,
                torch.multinomial(topk_probs, 1, generator=sample_rng),
            )
            x = torch.cat((x, idx_next), dim=1)

    return enc.decode(x[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Generate text with GPT-2 (124M)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(SCRIPT_DIR, "final_gpt2_124m.pt"),
        help="Path to trained checkpoint (.pt). Falls back to pretrained 'gpt2' if missing.",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
        help="Load pretrained HuggingFace GPT-2 weights instead of a local checkpoint.",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to generate from.")
    parser.add_argument("--max-tokens", type=int, default=200, help="Number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling cutoff.")
    parser.add_argument("--device", type=str, default=get_default_device(), help="Device (cuda/mps/cpu).")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(SCRIPT_DIR, "generated_samples.txt"),
        help="Output file path for generated samples.",
    )
    args = parser.parse_args()

    print(f"Using device: {args.device}")

    if args.pretrained:
        model = GPT2.from_pretrained(args.pretrained).to(args.device)
        model.eval()
    elif os.path.exists(args.checkpoint):
        print(f"Loading checkpoint from {args.checkpoint}...")
        model = load_model(args.checkpoint, args.device)
    else:
        print(
            f"Checkpoint '{args.checkpoint}' not found locally; "
            "falling back to pretrained 'gpt2' weights from HuggingFace."
        )
        model = GPT2.from_pretrained("gpt2").to(args.device)
        model.eval()

    prompts = (
        [args.prompt]
        if args.prompt is not None
        else [
            "Once upon a time in a distant galaxy,",
            "The secret to happiness is",
            "In the year 2050, artificial intelligence has",
        ]
    )

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("Generated Samples:\n")
        f.write("-" * 50 + "\n")

        for prompt in prompts:
            generated = generate_text(
                model,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device=args.device,
            )

            print(f"\nPrompt: {prompt}")
            print(f"Generated text:\n{generated}")
            print("-" * 50)

            f.write(f"\nPrompt: {prompt}\n")
            f.write(f"Generated text:\n{generated}\n")
            f.write("-" * 50 + "\n")

    print(f"\nSamples have been saved to '{args.output}'")


if __name__ == "__main__":
    main()
