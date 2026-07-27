"""
SiteGuard AI - Desktop GUI Application
PPE Compliance Detection System — Tkinter + matplotlib chart.
Run: python src/gui.py
"""

import os
import io
import sys
import json
import time
import base64
import random
import threading
import requests
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


API_URL = 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions'

API_MODEL = 'gemini-flash-lite-latest'

# Downscale before upload: a phone photo is several MB of base64, and image
# tokens scale with resolution. 512px is plenty to tell a hardhat from a bare
# head, and keeps each request well inside the free-tier token budget.
MAX_IMAGE_PX = 512
JPEG_QUALITY = 80

# Flash models spend tokens on internal reasoning before answering, and that
# counts against max_tokens. At 200 the JSON gets cut off mid-string
# (finish_reason "length"); 800 leaves room for the answer.
MAX_TOKENS = 800

# Free tier is rate limited per minute, so retry 429s rather than failing.
MAX_ATTEMPTS   = 4
RETRY_STATUSES = {429, 500, 502, 503, 504}

# ── Constants ──────────────────────────────────────────────────────────────────
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']

# Classes that indicate a PPE item is PRESENT — used only to colour the chart
# bars. Deliberately not a compliance test: "Safety-Vest" means a vest is worn,
# not that the worker is compliant. Compliance requires both items (see
# _display_result).
PPE_PRESENT = {'Hardhat', 'Safety-Vest'}

# Color palette
C_NAVY   = '#1a237e'
C_NAVY2  = '#283593'
C_WHITE  = '#ffffff'
C_BG     = '#f5f5f5'
C_PANEL  = '#e8eaf6'
C_ACCENT = '#c5cae9'
C_GREEN  = '#4caf50'
C_RED    = '#f44336'
C_GREY   = '#757575'

# Keyed by (has_hardhat, has_vest) — the advice depends on which items are
# missing, which a single class label cannot express.
RECOMMENDATIONS = {
    (True,  True):  'Worker is wearing both a hardhat and a safety vest. Safety compliance confirmed.',
    (False, True):  'ALERT: Worker is wearing a safety vest but NO hardhat. Head protection is mandatory on site.',
    (True,  False): 'ALERT: Worker is wearing a hardhat but NO high-visibility safety vest. Visibility protection is required on site.',
    (False, False): 'CRITICAL: Worker is missing both hardhat and safety vest. Full PPE required immediately. Stop work until compliant.',
}


def encode_image_for_api(path, max_px=MAX_IMAGE_PX, quality=JPEG_QUALITY):
    """Downscale an image and return it as a base64 JPEG data URL."""
    img = Image.open(path)

    # JPEG has no alpha channel, and PNG screenshots often carry one.
    if img.mode not in ('RGB', 'L'):
        img = img.convert('RGB')

    img.thumbnail((max_px, max_px), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

    return f'data:image/jpeg;base64,{b64}'


class SiteGuardApp:
    """Main application window for SiteGuard AI."""

    def __init__(self, root):
        self.root = root
        self.root.title('SiteGuard AI - PPE Compliance Detection')
        self.root.geometry('1150x700')
        self.root.minsize(950, 620)
        self.root.configure(bg=C_BG)

        self.img_path  = None
        self.api_key   = tk.StringVar(value=os.environ.get('GEMINI_API_KEY', ''))

        self._configure_styles()
        self._build_ui()

    # ── Setup ──────────────────────────────────────────────────────────────────

    def _configure_styles(self):
        """Configure ttk widget styles for a modern, professional look."""
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton',
                         font=('Segoe UI', 10, 'bold'), padding=7, relief='flat')
        style.configure('Horizontal.TProgressbar',
                         troughcolor=C_ACCENT, background=C_NAVY, thickness=14)
        style.configure('TSeparator', background=C_ACCENT)

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        """Build all top-level layout regions."""
        self._build_header()
        self._build_main_area()
        self._build_statusbar()

    def _build_header(self):
        """Dark navy header bar with app title and subtitle."""
        header = tk.Frame(self.root, bg=C_NAVY, height=68)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header, text='SiteGuard AI',
                 bg=C_NAVY, fg=C_WHITE,
                 font=('Segoe UI', 21, 'bold')).pack(side=tk.LEFT, padx=22, pady=12)
        tk.Label(header, text='PPE Compliance Detection System',
                 bg=C_NAVY, fg='#90caf9',
                 font=('Segoe UI', 11)).pack(side=tk.LEFT, pady=12)

    def _build_main_area(self):
        """Three-column layout: controls | image preview | results."""
        main = tk.Frame(self.root, bg=C_BG)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left — upload controls
        left = tk.Frame(main, bg=C_PANEL, width=230, relief=tk.RIDGE, bd=1)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
        left.pack_propagate(False)
        self._build_left_panel(left)

        # Center — image preview
        center = tk.Frame(main, bg=C_WHITE, relief=tk.RIDGE, bd=1)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6)
        self._build_center_panel(center)

        # Right — results
        right = tk.Frame(main, bg=C_PANEL, width=330, relief=tk.RIDGE, bd=1)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0))
        right.pack_propagate(False)
        self._build_right_panel(right)

    def _build_left_panel(self, parent):
        """Upload area, API key input, action buttons, and selected file name."""
        tk.Label(parent, text='Image Upload',
                 bg=C_PANEL, fg=C_NAVY,
                 font=('Segoe UI', 12, 'bold')).pack(pady=(14, 4))
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10)

        # API key entry
        tk.Label(parent, text='API Key:',
                 bg=C_PANEL, fg='#616161',
                 font=('Segoe UI', 8)).pack(anchor=tk.W, padx=14, pady=(10, 2))
        self.api_entry = tk.Entry(parent, textvariable=self.api_key,
                                   show='*', font=('Segoe UI', 8),
                                   bg=C_WHITE, relief=tk.GROOVE, bd=2)
        self.api_entry.pack(fill=tk.X, padx=14)

        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)

        # Dashed hint box
        hint = tk.Frame(parent, bg=C_ACCENT, relief=tk.GROOVE, bd=2, height=80)
        hint.pack(fill=tk.X, padx=14, pady=(0, 10))
        hint.pack_propagate(False)
        tk.Label(hint,
                 text='Click "Upload Image"\nto select a file\n(.jpg  /  .png)',
                 bg=C_ACCENT, fg=C_NAVY2,
                 font=('Segoe UI', 9), justify=tk.CENTER).pack(expand=True)

        # Buttons
        def _btn(parent, text, bg, command, state=tk.NORMAL):
            b = tk.Button(parent, text=text, bg=bg, fg=C_WHITE,
                          font=('Segoe UI', 10, 'bold'),
                          relief=tk.FLAT, cursor='hand2',
                          activebackground=bg, activeforeground=C_WHITE,
                          state=state, command=command)
            b.pack(fill=tk.X, padx=14, pady=4)
            return b

        _btn(parent, 'Upload Image', C_NAVY,    self._upload_image)
        self.analyse_btn = _btn(parent, 'Analyse', '#2e7d32', self._run_analysis, tk.DISABLED)
        _btn(parent, 'Clear',        C_GREY,    self._clear)

        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)

        self.file_label = tk.Label(parent, text='No file selected',
                                    bg=C_PANEL, fg=C_GREY,
                                    font=('Segoe UI', 8), wraplength=200, justify=tk.CENTER)
        self.file_label.pack(padx=10)

    def _build_center_panel(self, parent):
        """Large image preview area."""
        tk.Label(parent, text='Image Preview',
                 bg=C_WHITE, fg=C_NAVY,
                 font=('Segoe UI', 12, 'bold')).pack(pady=(10, 4))
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10)

        self.image_label = tk.Label(
            parent,
            text='No image loaded\n\nUpload an image to begin analysis',
            bg=C_WHITE, fg='#9e9e9e',
            font=('Segoe UI', 11),
        )
        self.image_label.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    def _build_right_panel(self, parent):
        """Results panel: compliance indicator, recommendation, probability chart."""
        tk.Label(parent, text='Analysis Results',
                 bg=C_PANEL, fg=C_NAVY,
                 font=('Segoe UI', 12, 'bold')).pack(pady=(14, 4))
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10)

        # Compliance indicator row
        ind_row = tk.Frame(parent, bg=C_PANEL)
        ind_row.pack(fill=tk.X, padx=14, pady=10)
        self.indicator_symbol = tk.Label(ind_row, text='—',
                                          bg=C_PANEL, fg=C_GREY,
                                          font=('Segoe UI', 30, 'bold'))
        self.indicator_symbol.pack(side=tk.LEFT)
        self.indicator_text = tk.Label(ind_row, text='Awaiting\nanalysis',
                                        bg=C_PANEL, fg=C_GREY,
                                        font=('Segoe UI', 11, 'bold'))
        self.indicator_text.pack(side=tk.LEFT, padx=8)

        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10, pady=6)

        # Recommendation
        self._label_pair(parent, 'Recommendation:')
        self.rec_label = tk.Label(parent, text='—',
                                   bg=C_PANEL, fg='#424242',
                                   font=('Segoe UI', 9),
                                   wraplength=295, justify=tk.LEFT)
        self.rec_label.pack(anchor=tk.W, padx=14, pady=(2, 8))

        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10)

        # Embedded bar chart
        self._label_pair(parent, 'Class Probabilities:', pady=(6, 0))
        self.chart_frame = tk.Frame(parent, bg=C_PANEL)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self._init_chart()

    def _label_pair(self, parent, text, pady=(0, 0)):
        """Helper: small grey caption label."""
        tk.Label(parent, text=text,
                 bg=C_PANEL, fg='#616161',
                 font=('Segoe UI', 9)).pack(anchor=tk.W, padx=14, pady=pady)

    def _build_statusbar(self):
        """Bottom status bar showing model status and last action."""
        bar = tk.Frame(self.root, bg=C_NAVY2, height=26)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        bar.pack_propagate(False)

        self.status_var = tk.StringVar()
        self.status_var.set('SiteGuard AI  |  Enter API key and upload an image')
        tk.Label(bar, textvariable=self.status_var,
                 bg=C_NAVY2, fg='#e8eaf6',
                 font=('Segoe UI', 9)).pack(side=tk.LEFT, padx=12, pady=4)

    # ── Chart ──────────────────────────────────────────────────────────────────

    def _init_chart(self):
        """Embed an empty matplotlib horizontal bar chart into the right panel."""
        self._fig = Figure(figsize=(3.1, 2.3), dpi=85, facecolor=C_PANEL)
        self._ax  = self._fig.add_subplot(111)
        self._ax.set_facecolor(C_PANEL)
        self._ax.barh(CLASS_NAMES, [0.0] * len(CLASS_NAMES), color=C_ACCENT)
        self._ax.set_xlim(0, 1)
        self._ax.tick_params(labelsize=7)
        self._ax.set_xlabel('Confidence', fontsize=7)
        self._fig.tight_layout(pad=0.8)

        self._canvas = FigureCanvasTkAgg(self._fig, master=self.chart_frame)
        self._canvas.draw()
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _update_chart(self, probs):
        """Redraw the bar chart with new probability values."""
        self._ax.clear()
        colors = [C_GREEN if name in PPE_PRESENT else C_RED for name in CLASS_NAMES]
        self._ax.barh(CLASS_NAMES, probs, color=colors)
        self._ax.set_xlim(0, 1)
        self._ax.set_facecolor(C_PANEL)
        self._ax.tick_params(labelsize=7)
        self._ax.set_xlabel('Probability', fontsize=7)
        self._fig.tight_layout(pad=0.8)
        self._canvas.draw()

    # ── Event handlers ─────────────────────────────────────────────────────────

    def _upload_image(self):
        """Open file dialog, display selected image in the preview panel."""
        path = filedialog.askopenfilename(
            title='Select Image',
            filetypes=[
                ('Image files', '*.jpg *.jpeg *.png *.bmp *.tiff'),
                ('All files', '*.*'),
            ],
        )
        if not path:
            return

        self.img_path = path
        self.file_label.config(text=os.path.basename(path), fg='#424242')

        try:
            img = Image.open(path)
            img.thumbnail((500, 500))
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo, text='')
            self.image_label.image = photo  # prevent garbage collection
        except Exception as exc:
            messagebox.showerror('Image Error', f'Could not open image:\n{exc}')
            return

        self.analyse_btn.config(state=tk.NORMAL)
        self.status_var.set(f'Image loaded: {os.path.basename(path)}  |  Click Analyse to run detection')

    def _run_analysis(self):
        """Validate API key is set, then launch the API call in a background thread."""
        key = self.api_key.get().strip()
        if not key:
            messagebox.showwarning('API Key Missing', 'Please enter your API key.')
            return

        self.analyse_btn.config(state=tk.DISABLED, text='Analysing...')
        self.status_var.set('Analysing image...')
        self.root.update_idletasks()

        threading.Thread(target=self._predict_thread, daemon=True).start()

    def _post_with_retry(self, payload, key):
        """POST to the API, retrying transient failures with exponential backoff.

        Raises the final HTTPError if every attempt fails.
        """
        headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}

        for attempt in range(1, MAX_ATTEMPTS + 1):
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=60)

            if resp.status_code not in RETRY_STATUSES:
                resp.raise_for_status()
                return resp

            if attempt == MAX_ATTEMPTS:
                resp.raise_for_status()

            # The API sends Retry-After on rate limits; fall back to backoff + jitter
            # so repeated clicks don't line up on the same retry schedule.
            try:
                delay = float(resp.headers.get('Retry-After', ''))
            except ValueError:
                delay = 0.0
            delay = max(delay, 2 ** (attempt - 1) + random.uniform(0, 0.5))

            self.root.after(
                0,
                self.status_var.set,
                f'API busy ({resp.status_code}) — retry {attempt}/{MAX_ATTEMPTS - 1} '
                f'in {delay:.1f}s...',
            )
            time.sleep(delay)

    @staticmethod
    def _parse_probabilities(result):
        """Turn the API's JSON into a normalised probability per class.

        Falls back to the older {"class", "confidence"} shape if the model
        ignores the distribution format, so a stray response still charts.
        """
        raw = result.get('probabilities')

        if not isinstance(raw, dict):
            # Legacy / degraded response: one class named, rest unknown.
            pred = str(result.get('class', '')).strip()
            if pred not in CLASS_NAMES:
                raise ValueError(f'Unexpected class from API: {pred!r}')
            conf = float(result.get('confidence', 0.0))
            spare = max(0.0, 1.0 - conf) / (len(CLASS_NAMES) - 1)
            return [conf if c == pred else spare for c in CLASS_NAMES]

        probs = []
        for name in CLASS_NAMES:
            try:
                probs.append(max(0.0, float(raw.get(name, 0.0))))
            except (TypeError, ValueError):
                probs.append(0.0)

        total = sum(probs)
        if total <= 0:
            raise ValueError(f'API returned no usable probabilities: {raw!r}')

        # Models routinely return values summing to 0.97 or 1.03; rescale so the
        # bars are comparable between runs.
        return [p / total for p in probs]

    @staticmethod
    def _parse_ppe_flags(result, pred_class):
        """Read the two PPE items as independent booleans.

        Compliance needs BOTH, so it cannot be derived from a single class
        label: "Safety-Vest" says a vest is worn but nothing about the head.
        Falls back to inferring from the class name, which can never report
        both items present — a false VIOLATION is the safe way to be wrong.
        """
        def flag(key, default):
            value = result.get(key, None)
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in ('true', 'yes', '1')
            return default

        return (
            flag('hardhat', pred_class in ('Hardhat', 'No-Safety-Vest')),
            flag('vest', pred_class == 'Safety-Vest'),
        )

    def _predict_thread(self):
        """Background thread: send image to Gemini API, parse result, update UI."""
        try:
            key = self.api_key.get().strip()

            data_url = encode_image_for_api(self.img_path)

            payload = {
                'model': API_MODEL,
                'messages': [{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image_url',
                            'image_url': {'url': data_url}
                        },
                        {
                            'type': 'text',
                            'text': (
                                'You are a PPE safety inspector for construction sites.\n'
                                'Assess the person in this image against these classes:\n'
                                '- Hardhat: wearing a hardhat/helmet\n'
                                '- Safety-Vest: wearing a safety vest\n'
                                '- No-Hardhat: NOT wearing a hardhat\n'
                                '- No-Safety-Vest: has hardhat but NO safety vest\n'
                                '- No-PPE: no hardhat AND no safety vest\n\n'
                                'Give a probability for EVERY class, reflecting how '
                                'likely each one is. They must sum to 1.0. Spread the '
                                'probability to show genuine uncertainty — do not put '
                                '1.0 on one class unless the image is unambiguous.\n\n'
                                'Also report the two PPE items SEPARATELY and literally:\n'
                                '- hardhat: true only if a rigid hard hat / safety helmet '
                                'is actually on the person\'s head (a cloth cap or bare '
                                'head is false)\n'
                                '- vest: true only if a high-visibility safety vest is '
                                'being worn\n'
                                'A person can wear one without the other. Judge each '
                                'independently of the class probabilities.\n\n'
                                'Reply with JSON only, no extra text, in exactly this '
                                'shape. Every <...> is a placeholder you must replace '
                                'with your own value for THIS image — never copy the '
                                'placeholder text itself:\n'
                                '{"reason": "<one short sentence naming what you see on '
                                'the head and on the torso>", '
                                '"hardhat": <true or false>, "vest": <true or false>, '
                                '"probabilities": {"Hardhat": <number>, '
                                '"No-Hardhat": <number>, "No-PPE": <number>, '
                                '"No-Safety-Vest": <number>, "Safety-Vest": <number>}}'
                            )
                        }
                    ]
                }],
                'max_tokens': MAX_TOKENS,
            }

            resp = self._post_with_retry(payload, key)
            content = resp.json()['choices'][0]['message']['content'].strip()

            # Strip markdown code fences if model wraps JSON in ```
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]

            result = json.loads(content)
            probs = self._parse_probabilities(result)

            # Predicted class is simply the highest-probability one.
            top = max(range(len(CLASS_NAMES)), key=lambda i: probs[i])
            pred_class = CLASS_NAMES[top]
            confidence = probs[top] * 100
            has_hardhat, has_vest = self._parse_ppe_flags(result, pred_class)

            self.root.after(0, self._display_result, pred_class, confidence,
                            probs, has_hardhat, has_vest)

        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None

            if status in (400, 401, 403):
                msg = (f'Request rejected (HTTP {status}).\n\n'
                       'Check the API key is correct and active.')
            elif status == 404:
                msg = (f'Model not found (HTTP 404).\n\n'
                       'The model may have been renamed or is unavailable.')
            elif status == 413:
                msg = 'Image too large (HTTP 413).\n\nTry a smaller image.'
            elif status == 429:
                msg = (f'Quota exhausted (HTTP 429) after {MAX_ATTEMPTS} attempts.\n\n'
                       'Wait a minute and retry.')
            elif status in RETRY_STATUSES:
                msg = (f'Service unavailable (HTTP {status}) — {MAX_ATTEMPTS} attempts failed.\n\n'
                       'Try again in a few minutes.')
            else:
                msg = f'Classification error: {exc}'

            self.root.after(0, self._analysis_error, msg)
        except requests.exceptions.RequestException as exc:
            self.root.after(0, self._analysis_error, f'Network error:\n{exc}')
        except Exception as exc:
            self.root.after(0, self._analysis_error, str(exc))

    def _display_result(self, pred_class, confidence, probs, has_hardhat, has_vest):
        """Update all result widgets with the inference output (runs on main thread)."""
        # Full PPE means both items — a vest alone is still a violation.
        compliant = has_hardhat and has_vest

        if compliant:
            self.indicator_symbol.config(text='✔', fg=C_GREEN)
            self.indicator_text.config(text='COMPLIANT', fg=C_GREEN)
        else:
            self.indicator_symbol.config(text='✘', fg=C_RED)
            self.indicator_text.config(text='VIOLATION', fg=C_RED)

        self.rec_label.config(text=RECOMMENDATIONS[(has_hardhat, has_vest)])

        self._update_chart(probs)

        self.analyse_btn.config(state=tk.NORMAL, text='Analyse')
        self.status_var.set(
            f'Hardhat: {"YES" if has_hardhat else "NO"}  |  '
            f'Vest: {"YES" if has_vest else "NO"}  |  '
            f'Top class: {pred_class} ({confidence:.1f}%)  |  '
            + ('COMPLIANT' if compliant else 'VIOLATION')
        )

    def _analysis_error(self, error_msg):
        """Handle inference errors (runs on main thread)."""
        self.analyse_btn.config(state=tk.NORMAL, text='Analyse')
        self.status_var.set('Analysis failed')
        messagebox.showerror('Analysis Error', f'Prediction failed:\n{error_msg}')

    def _clear(self):
        """Reset all panels to their initial state."""
        self.img_path = None

        self.image_label.config(
            image='',
            text='No image loaded\n\nUpload an image to begin analysis',
        )
        self.image_label.image = None
        self.file_label.config(text='No file selected', fg=C_GREY)

        self.indicator_symbol.config(text='—', fg=C_GREY)
        self.indicator_text.config(text='Awaiting\nanalysis', fg=C_GREY)
        self.rec_label.config(text='—')

        self._update_chart([0.0] * len(CLASS_NAMES))
        self.analyse_btn.config(state=tk.DISABLED)

        self.status_var.set('SiteGuard AI  |  Ready')


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    """Launch the SiteGuard AI desktop application."""
    root = tk.Tk()
    SiteGuardApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
