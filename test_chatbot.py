"""Diagnostic smoke test for the DermaVision Gemini chatbot.
Run from backend after setting GEMINI_API_KEY in .env.
"""
from utils.chatbot import ask_gemini

if __name__ == "__main__":
    answer = ask_gemini("Hello! Reply with exactly: DermaVision chatbot is working.")
    print("\n--- Gemini test result ---")
    print(answer)
