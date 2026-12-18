"""هسّا — local desktop translator and training monitor (Tkinter)."""
from __future__ import annotations

import json
import threading
import tempfile
import time
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
try:
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    np = sd = sf = None

import torch

from audio_asr import transcribe_audio
from model import MODEL_SPECS, load_transformer, tuned_path


ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARABIC_SOURCE = "لهجتنا الأردنية/الشامية"
DIRECTIONS = {ARABIC_SOURCE: "ar_to_en", "English": "en_to_ar"}
EXAMPLES = ["شو الأخبار؟", "وينك مختفي؟", "يعطيك العافية، بشوفك بكرا.", "I will call you later."]
WINE, WINE_DARK, SAND, PAPER, INK, TEAL, GOLD = "#702432", "#4b1722", "#f3e3da", "#fffaf6", "#302024", "#087f83", "#c28a54"
MODEL_CACHE = {}


def get_model(checkpoint):
    key = str(checkpoint)
    if key not in MODEL_CACHE:
        MODEL_CACHE[key] = load_transformer(key, device=DEVICE)
    return MODEL_CACHE[key]


@torch.inference_mode()
def predict(text, checkpoint):
    tokenizer, model = get_model(checkpoint)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    tokens = model.generate(**encoded, num_beams=4, max_new_tokens=128)
    return tokenizer.decode(tokens[0], skip_special_tokens=True).strip()


def read_training_logs(direction):
    model_dir = tuned_path(ROOT, direction)
    paths = list(model_dir.glob("checkpoint-*/trainer_state.json")) + [model_dir / "trainer_state.json"]
    states = []
    for path in paths:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            states.append((int(state.get("global_step", 0)), state.get("log_history", [])))
        except (OSError, ValueError, TypeError):
            pass
    return max(states, key=lambda item: item[0])[1] if states else []


def color_mix(ratio):
    low, high = (220, 241, 235), (112, 36, 50)
    rgb = tuple(round(a + (b - a) * ratio) for a, b in zip(low, high))
    return "#%02x%02x%02x" % rgb


class ScrollableTab(ttk.Frame):
    """A notebook tab with its own vertical scrollbar and mouse-wheel support."""
    def __init__(self, parent):
        super().__init__(parent, style="TFrame")
        self.canvas = tk.Canvas(self, bg=SAND, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.content = ttk.Frame(self.canvas, style="TFrame")
        self.window_id = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.content.bind("<Configure>", self._update_scroll_region)
        self.canvas.bind("<Configure>", self._resize_content)

    def _update_scroll_region(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _resize_content(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def contains(self, widget):
        if widget is None:
            return False
        widget_path = str(widget)
        canvas_path = str(self.canvas)
        return widget_path == canvas_path or widget_path.startswith(canvas_path + ".")


class HassaDesktop:
    def __init__(self, root):
        self.root = root
        root.title("هسّا | مترجم اللهجة الأردنية")
        root.configure(bg=SAND)
        root.minsize(1120, 780)
        try:
            root.state("zoomed")
        except tk.TclError:
            root.geometry("1440x950")
        self.direction = tk.StringVar(value=ARABIC_SOURCE)
        self.compare = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value=f"الجهاز: {'GPU' if DEVICE == 'cuda' else 'CPU'}  ·  التطبيق يعمل محلياً")
        self.recording = False
        self.audio_stream = None
        self.audio_chunks = []
        self.record_sample_rate = 16000
        self._setup_styles()
        self.app_icon = self._make_window_icon()
        root.iconphoto(True, self.app_icon)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.scroll_tabs = []
        self._build_ui()
        root.bind_all("<MouseWheel>", self._on_mousewheel)
        root.bind_all("<Button-4>", lambda event: self._scroll_pointer(event, -1))
        root.bind_all("<Button-5>", lambda event: self._scroll_pointer(event, 1))
        self.refresh_metrics()

    def close(self):
        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                pass
        self.root.destroy()

    def _make_window_icon(self):
        image = tk.PhotoImage(width=64, height=64)
        image.put(WINE_DARK, to=(0, 0, 64, 64))
        layers = [[(8, 32)], [(27, 17), (27, 32), (27, 47)], [(45, 23), (45, 41)], [(57, 32)]]
        for left, right in zip(layers, layers[1:]):
            for x1, y1 in left:
                for x2, y2 in right:
                    steps = max(abs(x2-x1), abs(y2-y1))
                    for t in range(steps + 1):
                        x = round(x1 + (x2-x1)*t/max(steps,1))
                        y = round(y1 + (y2-y1)*t/max(steps,1))
                        image.put("#bd8c7b", to=(x, y))
        for layer in layers:
            for cx, cy in layer:
                for y in range(cy-5, cy+6):
                    for x in range(cx-5, cx+6):
                        if (x-cx)**2 + (y-cy)**2 <= 25:
                            image.put("#fffaf6", to=(x,y))
                        if (x-cx)**2 + (y-cy)**2 <= 9:
                            image.put(WINE, to=(x,y))
        return image

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=SAND)
        style.configure("Card.TFrame", background=PAPER)
        style.configure("TLabel", background=SAND, foreground=INK, font=("Segoe UI", 11))
        style.configure("Card.TLabel", background=PAPER, foreground=INK, font=("Segoe UI", 11))
        style.configure("Title.TLabel", background=WINE_DARK, foreground="#fffaf6", font=("Segoe UI", 29, "bold"))
        style.configure("Subtitle.TLabel", background=WINE_DARK, foreground="#f5ddd3", font=("Segoe UI", 13))
        style.configure("Section.TLabel", background=PAPER, foreground=WINE_DARK, font=("Segoe UI", 17, "bold"))
        style.configure("Hint.TLabel", background=PAPER, foreground="#826c68", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=(11, 8), background="#fffaf6", foreground=WINE_DARK)
        style.map("TButton", background=[("active", "#ead3c8")])
        style.configure("Accent.TButton", font=("Segoe UI", 14, "bold"), padding=(15, 11), background=WINE, foreground="#fffaf6")
        style.map("Accent.TButton", background=[("active", WINE_DARK)])
        style.configure("Record.TButton", font=("Segoe UI", 10, "bold"), padding=(10, 8), background="#fff2ee", foreground="#9a2635")
        style.map("Record.TButton", background=[("active", "#f2d3cb")])
        style.configure("StopRecord.TButton", font=("Segoe UI", 10, "bold"), padding=(10, 8), background="#a82b38", foreground="#fffaf6")
        style.map("StopRecord.TButton", background=[("active", "#7e1e2b")])
        style.configure("TCheckbutton", background=PAPER, foreground=INK, font=("Segoe UI", 10))
        style.configure("TCombobox", padding=7, fieldbackground=PAPER, background=PAPER, foreground=INK)
        style.configure("TLabelframe", background=PAPER, bordercolor="#dec5b9")
        style.configure("TLabelframe.Label", background=PAPER, foreground=WINE_DARK, font=("Segoe UI", 14, "bold"))
        style.configure("TNotebook", background=SAND, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(22, 10), font=("Segoe UI", 11, "bold"), background="#ead7cc", foreground=WINE_DARK)
        style.map("TNotebook.Tab", background=[("selected", PAPER)], foreground=[("selected", WINE_DARK)])

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=(22, 18))
        outer.pack(fill="both", expand=True)
        hero = tk.Frame(outer, bg=WINE_DARK, padx=28, pady=19, highlightthickness=1, highlightbackground="#bd8c7b")
        hero.pack(fill="x", pady=(0, 16))
        hero_text = tk.Frame(hero, bg=WINE_DARK)
        hero_text.pack(side="right", fill="y")
        ttk.Label(hero_text, text="🇯🇴  حكي بلادنا، بتقنية الشبكات العصبية", style="Subtitle.TLabel").pack(anchor="e")
        ttk.Label(hero_text, text="هسّا", style="Title.TLabel").pack(anchor="e", pady=(3, 0))
        ttk.Label(hero_text, text="مترجم اللهجة الأردنية والإنجليزية · من لغتك إلى لهجتنا", style="Subtitle.TLabel").pack(anchor="e", pady=(4, 0))
        self.network_canvas = tk.Canvas(hero, width=235, height=118, bg=WINE_DARK, highlightthickness=0)
        self.network_canvas.pack(side="left", padx=25)
        self._draw_network_mark()

        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)
        translation_page = ScrollableTab(notebook)
        evaluation_page = ScrollableTab(notebook)
        report_page = ScrollableTab(notebook)
        self.scroll_tabs = [translation_page, evaluation_page, report_page]
        translation_tab = ttk.Frame(translation_page.content, padding=(0, 12, 0, 12))
        evaluation_tab = ttk.Frame(evaluation_page.content, padding=(0, 12, 0, 12))
        run_report_tab = ttk.Frame(report_page.content, padding=(0, 12, 0, 12))
        translation_tab.pack(fill="both", expand=True)
        evaluation_tab.pack(fill="both", expand=True)
        run_report_tab.pack(fill="both", expand=True)
        notebook.add(translation_page, text="الترجمة")
        notebook.add(evaluation_page, text="التقييم والرسوم")
        notebook.add(report_page, text="ملخص التشغيل")
        notebook.bind("<<NotebookTabChanged>>", lambda _event: self.root.after_idle(self.refresh_metrics))
        self._build_run_report(run_report_tab)

        workspace = ttk.Frame(translation_tab)
        workspace.pack(fill="both", expand=True)
        workspace.columnconfigure(0, weight=10, uniform="panels")
        workspace.columnconfigure(1, weight=0)
        workspace.columnconfigure(2, weight=11, uniform="panels")
        workspace.rowconfigure(0, weight=1)

        self.output_panel = ttk.Frame(workspace, style="Card.TFrame", padding=17)
        self.output_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._build_output_panel()
        self.swap_icon = tk.Canvas(workspace, width=62, height=62, bg=SAND, highlightthickness=0, cursor="hand2")
        self.swap_icon.grid(row=0, column=1, padx=3, sticky="n")
        self.swap_icon.create_oval(3, 3, 59, 59, fill=WINE, outline="#dfc3b7", width=3)
        self.swap_icon.create_line(17, 25, 45, 25, fill="#fffaf6", width=3, arrow=tk.LAST, arrowshape=(9, 10, 4))
        self.swap_icon.create_line(45, 39, 17, 39, fill="#fffaf6", width=3, arrow=tk.LAST, arrowshape=(9, 10, 4))
        self.swap_icon.bind("<Button-1>", lambda _event: self.swap_direction())
        self.swap_icon.bind("<Enter>", lambda _event: self.swap_icon.itemconfigure(1, fill=WINE_DARK))
        self.swap_icon.bind("<Leave>", lambda _event: self.swap_icon.itemconfigure(1, fill=WINE))
        self.input_panel = ttk.Frame(workspace, style="Card.TFrame", padding=17)
        self.input_panel.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        self._build_input_panel()

        eval_box = ttk.LabelFrame(evaluation_tab, text="تقييم النموذج والتعلّم · TRAINING / DEV", padding=13)
        eval_box.pack(fill="both", expand=True)
        eval_top = ttk.Frame(eval_box, style="Card.TFrame")
        eval_top.pack(fill="x")
        ttk.Label(eval_top, text="اتجاه السجلات:", style="Card.TLabel").pack(side="right", padx=(8, 4))
        self.metrics_direction = ttk.Combobox(eval_top, state="readonly", values=list(DIRECTIONS), width=26)
        self.metrics_direction.set(ARABIC_SOURCE)
        self.metrics_direction.pack(side="right")
        self.metrics_direction.bind("<<ComboboxSelected>>", lambda _e: self.refresh_metrics())
        ttk.Button(eval_top, text="تحديث الرسوم", command=self.refresh_metrics).pack(side="right", padx=10)
        self.metrics_summary = ttk.Label(eval_top, text="", style="Card.TLabel")
        self.metrics_summary.pack(side="left", padx=8)
        self.chart_canvas = tk.Canvas(eval_box, height=215, bg="#fffdfb", highlightthickness=1, highlightbackground="#e3d0c6")
        self.chart_canvas.pack(fill="x", pady=(12, 9))
        self.heat_canvas = tk.Canvas(eval_box, height=178, bg="#fffdfb", highlightthickness=1, highlightbackground="#e3d0c6")
        self.heat_canvas.pack(fill="x")
        ttk.Label(eval_box, text="القيم من سجل التدريب المحفوظ، لا من مجموعة test؛ تدرّج اللون نسبي داخل كل مقياس ولا يمثل أوزان الشبكة.", style="Hint.TLabel", wraplength=1100).pack(anchor="e", pady=(6, 0))

        self.status_label = tk.Label(outer, textvariable=self.status, bg=SAND, fg="#60464a", font=("Segoe UI", 9), anchor="e")
        self.status_label.pack(fill="x", pady=(8, 0))

    def _scroll_pointer(self, event, units):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        for page in self.scroll_tabs:
            if page.contains(widget):
                page.canvas.yview_scroll(units, "units")
                return "break"

    def _on_mousewheel(self, event):
        units = -1 if event.delta > 0 else 1
        return self._scroll_pointer(event, units)

    def _build_run_report(self, parent):
        report_path = ROOT / "training_run_summary.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ttk.Label(parent, text="ما في ملخص تشغيل محفوظ. أضيفي training_run_summary.json إلى مجلد المشروع.", style="Section.TLabel").pack(anchor="e", pady=16)
            return

        countries = ttk.LabelFrame(parent, text="بيانات التدريب والتطوير المسجلة", padding=10)
        countries.pack(fill="x", pady=(0, 12))
        train_counts = "   ·   ".join(f"{key}: {value:,}" for key, value in report["train_country_counts"].items())
        dev_counts = "   ·   ".join(f"{key}: {value:,}" for key, value in report["dev_country_counts"].items())
        ttk.Label(countries, text=f"TRAIN  ({sum(report['train_country_counts'].values()):,} pairs)     {train_counts}", style="Card.TLabel").pack(anchor="w", pady=3)
        ttk.Label(countries, text=f"DEV  ({sum(report['dev_country_counts'].values()):,} pairs)     {dev_counts}", style="Card.TLabel").pack(anchor="w", pady=3)

        cards = ttk.Frame(parent)
        cards.pack(fill="both", expand=True)
        for column, (direction, detail) in enumerate(report["directions"].items()):
            title = "Arabic → English" if direction == "ar_to_en" else "English → Arabic"
            card = tk.Frame(cards, bg=PAPER, highlightthickness=1, highlightbackground="#dfc9bd", padx=18, pady=15)
            card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 8 if column == 0 else 0))
            cards.columnconfigure(column, weight=1)
            tk.Label(card, text=title, bg=PAPER, fg=WINE_DARK, font=("Segoe UI", 17, "bold"), anchor="e").pack(fill="x")
            tk.Label(card, text=detail["base_checkpoint"], bg=PAPER, fg="#78635f", font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(2, 10))
            total_runtime = int(detail["train_runtime_seconds"])
            hours, remainder = divmod(total_runtime, 3600)
            minutes = remainder // 60
            rows = [
                ("Training pairs", f"{detail['train_examples']:,}"),
                ("Development pairs", f"{detail['dev_examples']:,}"),
                ("Epochs / steps", f"{report['epochs']} / {report['steps_per_direction']:,}"),
                ("Final average train_loss", f"{detail['final_train_loss_average']:.4f}"),
                ("Training runtime", f"{hours}h {minutes}m"),
                ("Saved model", detail["saved_checkpoint"]),
            ]
            facts = tk.Frame(card, bg=PAPER)
            facts.pack(fill="x")
            for label, value in rows:
                line = tk.Frame(facts, bg=PAPER)
                line.pack(fill="x", pady=2)
                tk.Label(line, text=label, bg=PAPER, fg="#725e5e", font=("Segoe UI", 10), anchor="w").pack(side="left")
                tk.Label(line, text=value, bg=PAPER, fg=INK, font=("Segoe UI", 10, "bold"), anchor="e").pack(side="right")
            tk.Label(card, text="DEV EVAL LOSS BY EPOCH", bg=PAPER, fg=TEAL, font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", pady=(13, 5))
            epoch_row = tk.Frame(card, bg=PAPER)
            epoch_row.pack(fill="x")
            for epoch, value in enumerate(detail["dev_eval_loss_by_epoch"], start=1):
                epoch_cell = tk.Frame(epoch_row, bg="#f3e7df", padx=10, pady=8)
                epoch_cell.pack(side="left", fill="x", expand=True, padx=(0, 5))
                tk.Label(epoch_cell, text=f"Epoch {epoch}", bg="#f3e7df", fg="#755e5d", font=("Segoe UI", 9)).pack()
                tk.Label(epoch_cell, text=f"{value:.4f}", bg="#f3e7df", fg=WINE_DARK, font=("Segoe UI", 12, "bold")).pack()

        notes = ttk.LabelFrame(parent, text="ملاحظات من سجل التشغيل", padding=9)
        notes.pack(fill="x", pady=(12, 0))
        for note in report["notes"]:
            ttk.Label(notes, text=f"•  {note}", style="Card.TLabel", wraplength=1250).pack(anchor="w", pady=2)

    def _draw_network_mark(self):
        c = self.network_canvas
        layers = [[(23, 59)], [(91, 22), (91, 59), (91, 96)], [(159, 38), (159, 80)], [(218, 59)]]
        for left, right in zip(layers, layers[1:]):
            for x1, y1 in left:
                for x2, y2 in right:
                    c.create_line(x1, y1, x2, y2, fill="#bd8c7b", width=2)
        for layer in layers:
            for x, y in layer:
                c.create_oval(x-8, y-8, x+8, y+8, fill="#fffaf6", outline="#d59b7c", width=3)

    def _build_input_panel(self):
        ttk.Label(self.input_panel, text="النص المراد ترجمته", style="Section.TLabel").pack(anchor="e")
        ttk.Label(self.input_panel, text="اكتبي باللهجة الأردنية أو الإنجليزية", style="Hint.TLabel").pack(anchor="e", pady=(2, 8))
        self.language_combo = ttk.Combobox(self.input_panel, textvariable=self.direction, values=list(DIRECTIONS), state="readonly", font=("Segoe UI", 11))
        self.language_combo.pack(fill="x", pady=(0, 9))
        self.language_combo.bind("<<ComboboxSelected>>", lambda _e: self._change_direction())
        self.source_box = tk.Text(self.input_panel, height=5, wrap="word", font=("Segoe UI", 14), bg="#fffdfb", fg=INK, insertbackground=WINE, relief="solid", bd=1, padx=12, pady=11, undo=True)
        self.source_box.pack(fill="x")
        self.source_box.focus_set()
        ttk.Label(self.input_panel, text="جمل سريعة للتجربة", style="Hint.TLabel").pack(anchor="e", pady=(10, 4))
        examples = ttk.Frame(self.input_panel, style="Card.TFrame")
        examples.pack(fill="x")
        for i, example in enumerate(EXAMPLES):
            ttk.Button(examples, text=example, command=lambda value=example: self._set_source(value)).grid(row=i//2, column=i%2, sticky="ew", padx=3, pady=3)
        examples.columnconfigure(0, weight=1)
        examples.columnconfigure(1, weight=1)
        controls = ttk.Frame(self.input_panel, style="Card.TFrame")
        controls.pack(fill="x", pady=(8, 5))
        ttk.Checkbutton(controls, text="قارن OPUS-MT بالنموذج المدرّب", variable=self.compare).pack(side="right")
        self.record_button = tk.Button(controls, text="● تسجيل مباشر", command=self.toggle_recording, bg="#fff2ee", fg="#9a2635", activebackground="#f2d3cb", activeforeground=WINE_DARK, relief="solid", bd=1, font=("Segoe UI", 10, "bold"), padx=10, pady=6, cursor="hand2")
        self.record_button.pack(side="left")
        self.audio_status = tk.StringVar(value="جاهز للتسجيل المباشر من الميكروفون.")
        tk.Label(self.input_panel, textvariable=self.audio_status, bg=PAPER, fg=TEAL, font=("Segoe UI", 9), anchor="e").pack(fill="x", pady=(3, 2))
        self.translate_button = tk.Button(self.input_panel, text="ترجم الآن  ✦", command=self.translate, bg=WINE, fg="#fffaf6", activebackground=WINE_DARK, activeforeground="#fffaf6", relief="flat", bd=0, font=("Segoe UI", 14, "bold"), cursor="hand2", height=2)
        self.translate_button.pack(fill="x", pady=(7, 0))

    def _build_output_panel(self):
        ttk.Label(self.output_panel, text="الترجمة", style="Section.TLabel").pack(anchor="e")
        ttk.Label(self.output_panel, text=" ", style="Hint.TLabel").pack(anchor="e", pady=(2, 10))
        self.result_area = ttk.Frame(self.output_panel, style="Card.TFrame")
        self.result_area.pack(fill="both", expand=True)
        self._show_placeholder()

    def _show_placeholder(self):
        for child in self.result_area.winfo_children():
            child.destroy()
        tk.Label(self.result_area, text="الترجمة رح تظهر هون…\n\nاكتبي النص في الصندوق المقابل واضغطي «ترجم الآن».", bg="#fffdfb", fg="#7b6663", font=("Segoe UI", 14), justify="center", padx=20, pady=35, wraplength=500).pack(fill="both", expand=True)

    def _set_source(self, value):
        self.source_box.delete("1.0", "end")
        self.source_box.insert("1.0", value)
        self.source_box.focus_set()

    def _change_direction(self):
        self.metrics_direction.set(self.direction.get())

    def swap_direction(self):
        old = self.direction.get()
        new = "English" if old == ARABIC_SOURCE else ARABIC_SOURCE
        output = self._get_current_output()
        if output:
            self._set_source(output)
        self.direction.set(new)
        self.metrics_direction.set(new)
        self._show_placeholder()
        self.root.after(250, self.refresh_metrics)

    def _get_current_output(self):
        for child in self.result_area.winfo_children():
            boxes = child.winfo_children()
            for widget in boxes:
                if isinstance(widget, tk.Text):
                    return widget.get("1.0", "end-1c").strip()
        return ""

    def translate(self):
        text = self.source_box.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showinfo("هسّا", "اكتبي نصاً أولاً حتى نترجمه.")
            return
        direction = DIRECTIONS[self.direction.get()]
        compare = self.compare.get()
        self.translate_button.configure(state="disabled")
        self.status.set("جاري تحميل النموذج أو تنفيذ الترجمة… قد يأخذ أول تشغيل وقتاً.")
        threading.Thread(target=self._translation_worker, args=(text, direction, compare), daemon=True).start()

    def _translation_worker(self, text, direction, compare):
        spec = MODEL_SPECS[direction]
        tuned = tuned_path(ROOT, direction)
        has_tuned = (tuned / "config.json").is_file()
        try:
            if compare:
                results = [("OPUS-MT · قبل fine-tuning", predict(text, spec["checkpoint"]), False)]
                if has_tuned:
                    results.append(("Levantine · بعد fine-tuning", predict(text, str(tuned)), True))
            else:
                checkpoint = str(tuned) if has_tuned else spec["checkpoint"]
                label = "النموذج المدرّب" if has_tuned else "OPUS-MT الأساسي"
                results = [(label, predict(text, checkpoint), has_tuned)]
            self.root.after(0, lambda: self._show_results(results, text, has_tuned, compare))
        except Exception as exc:
            self.root.after(0, lambda message=str(exc): self._translation_error(message))

    def _translation_error(self, message):
        self.translate_button.configure(state="normal")
        self.status.set("تعذرت الترجمة")
        messagebox.showerror("خطأ ترجمة", message[:700])

    def _show_results(self, results, source, has_tuned, compare):
        for child in self.result_area.winfo_children():
            child.destroy()
        for label, text, trained in results:
            card = tk.Frame(self.result_area, bg="#fffdfb", highlightbackground=("#a75c65" if trained else "#dfc9bd"), highlightthickness=1, padx=12, pady=9)
            card.pack(fill="x", expand=True, pady=5)
            tk.Label(card, text=label, bg="#fffdfb", fg=(WINE if trained else "#705d5c"), font=("Segoe UI", 10, "bold"), anchor="e").pack(fill="x")
            lines = max(2, len(text.splitlines()), len(text)//58+1)
            box = tk.Text(card, height=min(12, lines), wrap="word", font=("Segoe UI", 14), bg="#fffdfb", fg=INK, relief="flat", padx=2, pady=4)
            box.pack(fill="x")
            box.insert("1.0", text)
            box.configure(state="disabled")
        if compare and not has_tuned:
            self.status.set("الأوزان المدرّبة غير موجودة لهذا الاتجاه؛ المعروض حالياً OPUS-MT الأساسي.")
        else:
            self.status.set("اكتملت الترجمة · النموذج محفوظ في الذاكرة لتسريع الطلبات التالية.")
        self.translate_button.configure(state="normal")

    def toggle_recording(self):
        if self.recording:
            self.stop_recording()
            return
        if sd is None or np is None or sf is None:
            messagebox.showerror("المتطلبات الصوتية", "ثبّتي المتطلبات المحدّثة أولاً من Terminal:\npython -m pip install -r requirements.txt")
            return
        try:
            self.audio_chunks = []
            input_device = sd.query_devices(kind="input")
            if input_device["max_input_channels"] < 1:
                raise RuntimeError("ما في ميكروفون إدخال متاح على الجهاز.")
            self.record_sample_rate = int(input_device["default_samplerate"])
            self.audio_stream = sd.InputStream(samplerate=self.record_sample_rate, channels=1, dtype="float32", callback=self._record_callback)
            self.audio_stream.start()
            self.recording = True
            self.record_started_at = time.monotonic()
            self.record_button.configure(text="■ إيقاف التسجيل", bg="#a82b38", fg="#fffaf6", activebackground="#7e1e2b", activeforeground="#fffaf6")
            self.audio_status.set("التسجيل يعمل الآن — احكي ثم اضغطي إيقاف التسجيل.")
            self.status.set("التسجيل المباشر يعمل")
            self._update_record_timer()
        except Exception as exc:
            self.audio_stream = None
            self.audio_status.set(f"تعذر بدء التسجيل: {exc}")
            messagebox.showerror("الميكروفون", f"تعذر بدء التسجيل. تحققي من اتصال الميكروفون وصلاحية استخدامه.\n\n{exc}")
            self.status.set("تعذر بدء التسجيل")

    def _record_callback(self, audio, frames, time_info, status):
        self.audio_chunks.append(audio.copy())

    def _update_record_timer(self):
        if self.recording:
            elapsed = int(time.monotonic() - self.record_started_at)
            self.audio_status.set(f"التسجيل يعمل · {elapsed//60:02d}:{elapsed%60:02d} — اضغطي إيقاف التسجيل.")
            self.root.after(500, self._update_record_timer)

    def stop_recording(self):
        try:
            self.audio_stream.stop()
            self.audio_stream.close()
        except Exception:
            pass
        self.audio_stream = None
        self.recording = False
        self.record_button.configure(text="● تسجيل مباشر", bg="#fff2ee", fg="#9a2635", activebackground="#f2d3cb", activeforeground=WINE_DARK)
        if not self.audio_chunks:
            self.audio_status.set("ما وصل صوت من الميكروفون. تحققي من إعداد جهاز الإدخال.")
            self.status.set("ما وصل صوت من الميكروفون. جرّبي مرة ثانية.")
            return
        audio = np.concatenate(self.audio_chunks, axis=0).reshape(-1)
        self.audio_chunks = []
        if self.record_sample_rate != 16000 and len(audio):
            target_len = max(1, round(len(audio) * 16000 / self.record_sample_rate))
            audio = np.interp(np.linspace(0, len(audio)-1, target_len), np.arange(len(audio)), audio).astype("float32")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            audio_path = wav_file.name
        try:
            sf.write(audio_path, audio, 16000)
        except Exception as exc:
            Path(audio_path).unlink(missing_ok=True)
            messagebox.showerror("التسجيل", f"تعذر حفظ التسجيل المؤقت للصوت.\n\n{exc}")
            return
        self.audio_status.set("انتهى التسجيل؛ Whisper يفرّغ الصوت إلى نص الآن…")
        self.record_button.configure(state="disabled")
        self.status.set("انتهى التسجيل؛ جاري تفريغه باستخدام Whisper…")
        threading.Thread(target=self._audio_worker, args=(audio_path,), daemon=True).start()

    def _audio_worker(self, path):
        try:
            transcript, error = transcribe_audio(path)
        except Exception as exc:
            transcript, error = "", f"تعذّر تفريغ التسجيل: {exc}"
        finally:
            Path(path).unlink(missing_ok=True)
        self.root.after(0, lambda: self._audio_done(transcript, error))

    def _audio_done(self, transcript, error):
        self.record_button.configure(state="normal")
        if error:
            self.audio_status.set(f"فشل التفريغ: {error}")
            self.status.set("تعذر تفريغ الصوت")
            messagebox.showerror("الصوت", error)
            return
        self._set_source(transcript)
        self.audio_status.set("اكتمل التفريغ؛ النص صار في مربع الإدخال. اضغطي ترجمة الآن.")
        self.status.set("تم تفريغ الصوت إلى النص. اضغطي «ترجم الآن» لإكمال الترجمة.")

    def refresh_metrics(self):
        direction = DIRECTIONS.get(self.metrics_direction.get(), "ar_to_en")
        logs = read_training_logs(direction)
        train = [(int(x["step"]), float(x["loss"])) for x in logs if isinstance(x.get("step"), (int, float)) and isinstance(x.get("loss"), (int, float))]
        dev = [(int(x["step"]), float(x["eval_loss"])) for x in logs if isinstance(x.get("step"), (int, float)) and isinstance(x.get("eval_loss"), (int, float))]
        if not train:
            self.metrics_summary.configure(text="لا توجد سجلات تدريب محفوظة لهذا الاتجاه.")
            self.chart_canvas.delete("all")
            self.chart_canvas.create_text(20, 30, anchor="nw", text="Training and dev evaluation logs will appear here after training.", fill="#685457", font=("Segoe UI", 11))
            self.heat_canvas.delete("all")
            self.heat_canvas.create_text(20, 25, anchor="nw", text="TRAINING PARAMETER HEATMAP · No checkpoint logs found", fill=WINE, font=("Segoe UI", 11, "bold"))
            return
        train_step, train_value = train[-1]
        if dev:
            dev_step, dev_value = dev[-1]
            dev_text = f"Dev Eval Loss {dev_value:.4f} @ Step {dev_step:,}"
        else:
            dev_text = "Dev Eval Loss — (no evaluation log found)"
        self.metrics_summary.configure(text=f"Train Loss {train_value:.4f} @ Step {train_step:,}     ·     {dev_text}")
        self._draw_loss(train, dev)
        self._draw_heatmap(logs)

    def _draw_loss(self, train, dev):
        c = self.chart_canvas
        c.delete("all")
        c.update_idletasks()
        width = max(c.winfo_width(), 800)
        height = max(c.winfo_height(), 240)
        left, right, top, bottom = 75, 24, 35, 43
        values = [v for _, v in train+dev]
        y0, y1 = min(values), max(values)
        span = max(y1-y0, .1)
        y0 -= span*.1
        y1 += span*.1
        x0, x1 = min(s for s,_ in train+dev), max(s for s,_ in train+dev)
        x1 = max(x1, x0+1)
        px = lambda s: left+(s-x0)/(x1-x0)*(width-left-right)
        py = lambda v: top+(y1-v)/(y1-y0)*(height-top-bottom)
        c.create_text(16, 12, anchor="nw", text="TRAIN / DEV LOSS BY STEP", fill=TEAL, font=("Segoe UI", 10, "bold"))
        for i in range(5):
            val = y0+(y1-y0)*i/4
            yy = py(val)
            c.create_line(left, yy, width-right, yy, fill="#ece1da")
            c.create_text(left-8, yy, text=f"{val:.2f}", anchor="e", fill="#554448", font=("Segoe UI", 9))
        c.create_text(18, height/2, text="Loss", angle=90, fill="#554448", font=("Segoe UI", 9, "bold"))
        smooth = []
        window = max(1, min(10, len(train)//14))
        for i, (step, _) in enumerate(train):
            subset = [v for _,v in train[max(0,i-window+1):i+1]]
            smooth.extend((px(step), py(sum(subset)/len(subset))))
        if len(smooth) >= 4:
            c.create_line(*smooth, fill=WINE, width=3, smooth=True)
        raw = [coord for s,v in train for coord in (px(s),py(v))]
        if len(raw) >= 4:
            c.create_line(*raw, fill="#d8aaa0", width=1, dash=(2,3))
        dev_coords = [coord for s,v in dev for coord in (px(s),py(v))]
        if len(dev_coords) >= 4:
            c.create_line(*dev_coords, fill=TEAL, width=3, smooth=True)
        for s,v in dev:
            x,y=px(s),py(v)
            c.create_oval(x-4,y-4,x+4,y+4,fill=TEAL,outline=PAPER,width=1)
        c.create_text(left, height-17, text=f"Step {x0}", anchor="w", fill="#554448", font=("Segoe UI", 9))
        c.create_text(width-right, height-17, text=f"Step {x1}", anchor="e", fill="#554448", font=("Segoe UI", 9))
        c.create_line(width-520, 17, width-495, 17, fill="#d8aaa0", width=2, dash=(2,3))
        c.create_text(width-488, 17, text="Logged Train Loss", anchor="w", fill=INK, font=("Segoe UI", 8, "bold"))
        c.create_line(width-365, 17, width-340, 17, fill=WINE, width=3)
        c.create_text(width-333, 17, text="Smoothed Train Loss", anchor="w", fill=INK, font=("Segoe UI", 8, "bold"))
        c.create_line(width-180, 17, width-155, 17, fill=TEAL, width=3)
        c.create_text(width-148, 17, text="Dev Eval Loss", anchor="w", fill=INK, font=("Segoe UI", 8, "bold"))

    def _draw_heatmap(self, logs):
        c = self.heat_canvas
        c.delete("all")
        fields = [("Loss","loss"),("Grad Norm","grad_norm"),("Learning Rate","learning_rate"),("Epoch","epoch"),("Eval Loss","eval_loss")]
        per_step = {}
        for entry in logs:
            step = entry.get("step")
            if not isinstance(step,(int,float)):
                continue
            row = per_step.setdefault(int(step),{})
            for label,key in fields:
                value=entry.get(key)
                if isinstance(value,(int,float)):
                    row[label]=float(value)
        steps=sorted(per_step)[-8:]
        c.update_idletasks()
        width=max(c.winfo_width(),800)
        height=max(c.winfo_height(),178)
        label_w=150
        cell_w=max(75,(width-label_w-18)/max(len(steps),1))
        row_h=25
        c.create_text(12,7,anchor="nw",text="TRAINING PARAMETER HEATMAP  ·  RELATIVE LOW → HIGH WITHIN EACH ROW",fill=TEAL,font=("Segoe UI",9,"bold"))
        for j,step in enumerate(steps):
            x=label_w+j*cell_w
            c.create_text(x+cell_w/2,29,text=f"Step {step:,}",fill="#4b3437",font=("Segoe UI",9,"bold"))
        for i,(label,key) in enumerate(fields):
            y=39+i*row_h
            c.create_text(13,y+row_h/2,text=label,anchor="w",fill=WINE_DARK,font=("Segoe UI",10,"bold"))
            values=[per_step[s].get(label) for s in steps]
            present=[v for v in values if v is not None]
            lo,hi=(min(present),max(present)) if present else (0,0)
            for j,value in enumerate(values):
                x=label_w+j*cell_w+2
                if value is None:
                    color="#f0ebe7";shown="—";foreground="#938682"
                else:
                    ratio=(value-lo)/(hi-lo) if hi>lo else .18
                    color=color_mix(ratio);shown=f"{value:.2e}" if label=="Learning Rate" else (f"{value:.2f}" if label=="Epoch" else f"{value:.4f}")
                    foreground="#fffaf6" if ratio>.53 else INK
                c.create_rectangle(x,y+2,x+cell_w-4,y+row_h-2,fill=color,outline="")
                c.create_text(x+(cell_w-4)/2,y+row_h/2,text=shown,fill=foreground,font=("Segoe UI",9,"bold"))


def main():
    root = tk.Tk()
    HassaDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
