import tkinter as tk
from tkinter import ttk, messagebox
from deep_translator import GoogleTranslator
import pyttsx3

LANGUAGES = {
    "Auto Detect": "auto",
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Chinese (Simplified)": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
    "Russian": "ru",
}

engine = pyttsx3.init('sapi5')
voices = engine.getProperty('voices')

if len(voices) > 1:
    engine.setProperty('voice', voices[1].id)
elif len(voices) > 0:
    engine.setProperty('voice', voices[0].id)

engine.setProperty('rate', 170)
engine.setProperty('volume', 1.0)

def translate_text():
    src_lang_name = src_lang_var.get()
    tgt_lang_name = tgt_lang_var.get()
    text = input_text.get("1.0", tk.END).strip()

    if not text:
        messagebox.showwarning("Warning", "Please enter some text to translate.")
        return

    if src_lang_name not in LANGUAGES or tgt_lang_name not in LANGUAGES:
        messagebox.showerror("Error", "Please select valid source and target languages.")
        return

    src_code = LANGUAGES[src_lang_name]
    tgt_code = LANGUAGES[tgt_lang_name]

    try:
        translator = GoogleTranslator(source=src_code, target=tgt_code)
        translated = translator.translate(text)
        output_text.config(state=tk.NORMAL)
        output_text.delete("1.0", tk.END)
        output_text.insert(tk.END, translated)
        output_text.config(state=tk.DISABLED)
    except Exception as e:
        messagebox.showerror("Translation Error", f"Something went wrong:\n{e}")

def copy_translation():
    translated = output_text.get("1.0", tk.END).strip()
    if not translated:
        messagebox.showinfo("Info", "No translated text to copy.")
        return
    root.clipboard_clear()
    root.clipboard_append(translated)
    messagebox.showinfo("Copied", "Translated text copied to clipboard!")

def speak_translation():
    translated = output_text.get("1.0", tk.END).strip()
    if not translated:
        messagebox.showinfo("Info", "No translated text to speak.")
        return
    try:
        engine.stop()
        engine.say(translated)
        engine.runAndWait()
    except Exception as e:
        messagebox.showerror("Speech Error", f"Text-to-Speech failed:\n{e}")

def clear_text():
    input_text.delete("1.0", tk.END)
    output_text.config(state=tk.NORMAL)
    output_text.delete("1.0", tk.END)
    output_text.config(state=tk.DISABLED)

root = tk.Tk()
root.title("AI Language Translation Tool - CodeAlpha Task 1")
root.geometry("820x640")
root.resizable(False, False)

main_frame = ttk.Frame(root, padding=15)
main_frame.pack(fill=tk.BOTH, expand=True)

title_label = ttk.Label(main_frame, text="Language Translation Tool", font=("Segoe UI", 18, "bold"))
title_label.grid(row=0, column=0, columnspan=4, pady=(0, 10))

subtitle_label = ttk.Label(
    main_frame,
    text="Enter text, choose languages, and translate using AI-powered translation.",
    font=("Segoe UI", 10)
)
subtitle_label.grid(row=1, column=0, columnspan=4, pady=(0, 15))

src_label = ttk.Label(main_frame, text="Source Language:", font=("Segoe UI", 10, "bold"))
src_label.grid(row=2, column=0, sticky="w")

tgt_label = ttk.Label(main_frame, text="Target Language:", font=("Segoe UI", 10, "bold"))
tgt_label.grid(row=2, column=2, sticky="w")

src_lang_var = tk.StringVar(value="Auto Detect")
tgt_lang_var = tk.StringVar(value="Hindi")

src_lang_combo = ttk.Combobox(main_frame, textvariable=src_lang_var, values=list(LANGUAGES.keys()), state="readonly")
src_lang_combo.grid(row=3, column=0, columnspan=2, sticky="we", pady=5, padx=(0, 10))

tgt_lang_combo = ttk.Combobox(main_frame, textvariable=tgt_lang_var, values=list(LANGUAGES.keys()), state="readonly")
tgt_lang_combo.grid(row=3, column=2, columnspan=2, sticky="we", pady=5)

input_label = ttk.Label(main_frame, text="Input Text:", font=("Segoe UI", 10, "bold"))
input_label.grid(row=4, column=0, columnspan=4, sticky="w", pady=(10, 0))

input_text = tk.Text(main_frame, height=8, wrap=tk.WORD, font=("Segoe UI", 10))
input_text.grid(row=5, column=0, columnspan=4, sticky="nsew", pady=5)

translate_button = ttk.Button(main_frame, text="Translate", command=translate_text)
translate_button.grid(row=6, column=0, columnspan=4, pady=10)

output_label = ttk.Label(main_frame, text="Translated Text:", font=("Segoe UI", 10, "bold"))
output_label.grid(row=7, column=0, columnspan=4, sticky="w", pady=(10, 0))

output_text = tk.Text(main_frame, height=8, wrap=tk.WORD, font=("Segoe UI", 10), state=tk.DISABLED)
output_text.grid(row=8, column=0, columnspan=4, sticky="nsew", pady=5)

copy_button = ttk.Button(main_frame, text="Copy Translation", command=copy_translation)
copy_button.grid(row=9, column=0, pady=10, sticky="we")

speak_button = ttk.Button(main_frame, text="Speak", command=speak_translation)
speak_button.grid(row=9, column=1, pady=10, sticky="we", padx=5)

clear_button = ttk.Button(main_frame, text="Clear", command=clear_text)
clear_button.grid(row=9, column=2, pady=10, sticky="we", padx=5)

quit_button = ttk.Button(main_frame, text="Exit", command=root.destroy)
quit_button.grid(row=9, column=3, pady=10, sticky="we")

footer = ttk.Label(
    main_frame,
    text="Name: Mayank Singh (as developer)   |   Student ID: CA/DE1/3358   |   Internship: Artificial Intelligence Internship   |   Sponsored by Code Alpha",
    font=("Segoe UI", 9)
)
footer.grid(row=10, column=0, columnspan=4, pady=10)

for i in range(4):
    main_frame.columnconfigure(i, weight=1)

main_frame.rowconfigure(5, weight=1)
main_frame.rowconfigure(8, weight=1)

root.mainloop()
