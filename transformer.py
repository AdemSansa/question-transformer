"""
transformer.py
───────────────
Run this directly from the command line to transform any question.

Usage:
    python transformer.py
"""

import os
import json
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

# Load .env from the same folder as this script (works regardless of where you run from)
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# Llama model hosted on Groq
MODEL = "llama-3.3-70b-versatile"


def transform_question(question: str, api_key: str | None = None) -> dict:
    """
    Transforms a question/sentence into 5 different writing styles using Llama AI (via Groq).

    Args:
        question:  The sentence or question to transform.
        api_key:   Your Groq API key. Falls back to GROQ_API_KEY env var.

    Returns:
        A dict with keys:
            simpler, reverse_meaning, more_emotional, more_abstract, softer_tone
    """
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError(
            "No API key found.\n"
            "  → Set GROQ_API_KEY in your .env file  (recommended)\n"
            "  → Or pass it directly:  transform_question(q, api_key='gsk_...')\n"
            "  → Get a FREE key at: https://console.groq.com"
        )

    client = Groq(api_key=key)

    prompt = f"""
You are a professional psychology language expert and question transformer.

Rewrite the following sentence in exactly 5 different styles.

SENTENCE: "{question}"

Return ONLY a valid JSON object with exactly these 5 keys — no extra text, no markdown fences:
{{
  "simpler":          "A much simpler, shorter rephrasing",
  "reverse_meaning":  "A rephrasing that expresses the opposite or reverse meaning",
  "more_emotional":   "A rephrasing that is more emotionally intense and vivid",
  "more_abstract":    "A rephrasing using abstract and conceptual language",
  "softer_tone":      "A kinder, gentler, more comforting rephrasing"
}}

Rules:
- Each value must be a single sentence.
- Stay faithful to the original topic and theme.
- Return ONLY the JSON object, nothing else.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that always responds with valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1024,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if the model wraps its output
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Llama returned an unexpected format. Please try again.\nRaw output:\n{raw}"
        ) from e

    required = {"simpler", "reverse_meaning", "more_emotional", "more_abstract", "softer_tone"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"Missing keys in AI response: {missing}")

    return result


def print_result(question: str, result: dict) -> None:
    """Pretty-print the transformation to the terminal."""
    labels = {
        "simpler":         "🟢  Simpler",
        "reverse_meaning": "🔴  Reverse Meaning",
        "more_emotional":  "💜  More Emotional",
        "more_abstract":   "🔵  More Abstract",
        "softer_tone":     "🌸  Softer Tone",
    }
    line = "═" * 60
    print(f"\n{line}")
    print(f"  Original  ➜  {question}")
    print(line)
    for key, label in labels.items():
        print(f"\n  {label}:")
        print(f"      {result[key]}")
    print(f"\n{line}\n")


# ── Interactive CLI ──────────────────────────────────────────
if __name__ == "__main__":
    print("\n  ✨  Question Transformer  –  powered by Llama AI (Groq)")
    print("  ─────────────────────────────────────────────────────")
    print("  Tip: add  GROQ_API_KEY=your_key  to a .env file")
    print("       to skip the key prompt every time.\n")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        api_key = input("  Enter your Groq API key: ").strip()
        if not api_key:
            print("  No API key provided. Exiting.")
            raise SystemExit(1)

    print("  Type 'quit' to exit at any time.\n")

    while True:
        question = input("  Enter a sentence to transform:\n  ➜  ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            print("\n  Goodbye! 👋\n")
            break
        if not question:
            print("  Please enter a sentence.\n")
            continue

        print("\n  Calling Llama AI... ⏳")
        try:
            result = transform_question(question, api_key=api_key)
            print_result(question, result)
        except Exception as e:
            print(f"\n  ❌ Error: {e}\n")
