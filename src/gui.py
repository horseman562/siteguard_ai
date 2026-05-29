"""
SiteGuard AI - Desktop GUI Application
PPE Compliance Detection System — Tkinter + matplotlib embedded chart.
Run: python src/gui.py
"""

import os
import sys
import threading
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from tensorflow import keras
from tensorflow.keras.preprocessing import image as keras_image
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def _resource(relative):
    """Resolve path for both normal run and PyInstaller bundle."""
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), relative)


# ── Paths & constants ──────────────────────────────────────────────────────────
MODEL_PATH  = _resource(os.path.join('models', 'ppe_cnn_model.h5'))
IMG_SIZE    = (224, 224)
CLASS_NAMES = ['Hardhat', 'No-Hardhat', 'No-PPE', 'No-Safety-Vest', 'Safety-Vest']
COMPLIANT   = {'Hardhat', 'Safety-Vest'}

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

RECOMMENDATIONS = {
    'Hardhat':        'Worker is wearing a hardhat. Safety compliance confirmed.',
    'Safety-Vest':    'Worker is wearing a safety vest. Safety compliance confirmed.',
    'No-Hardhat':     'ALERT: Worker must wear a hardhat immediately. Head protection is mandatory on site.',
    'No-Safety-Vest': 'ALERT: Worker must wear a high-visibility safety vest. Visibility protection is required on site.',
    'No-PPE':         'CRITICAL: Worker is missing both hardhat and safety vest. Full PPE required immediately. Stop work until compliant.',
}


class SiteGuardApp:
    """Main application window for SiteGuard AI."""

    def __init__(self, root):
        self.root = root
        self.root.title('SiteGuard AI - PPE Compliance Detection')
        self.root.geometry('1150x700')
        self.root.minsize(950, 620)
        self.root.configure(bg=C_BG)

        self.model     = None
        self.img_path  = None
        self._model_error = ''

        self._configure_styles()
        self._load_model()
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

    def _load_model(self):
        """Attempt to load the trained CNN model from disk."""
        if os.path.exists(MODEL_PATH):
            try:
                self.model = keras.models.load_model(MODEL_PATH)
            except Exception as exc:
                self._model_error = str(exc)
        else:
            self._model_error = f'Model file not found:\n{MODEL_PATH}\nRun train_scratch.py first.'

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
        """Upload area, action buttons, and selected file name."""
        tk.Label(parent, text='Image Upload',
                 bg=C_PANEL, fg=C_NAVY,
                 font=('Segoe UI', 12, 'bold')).pack(pady=(14, 4))
        ttk.Separator(parent, orient='horizontal').pack(fill=tk.X, padx=10)

        # Dashed hint box
        hint = tk.Frame(parent, bg=C_ACCENT, relief=tk.GROOVE, bd=2, height=90)
        hint.pack(fill=tk.X, padx=14, pady=14)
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
        """Results panel: status indicator, class, confidence, recommendation, chart."""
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

        # Detected class
        self._label_pair(parent, 'Detected Class:')
        self.class_label = tk.Label(parent, text='—',
                                     bg=C_PANEL, fg=C_NAVY,
                                     font=('Segoe UI', 15, 'bold'))
        self.class_label.pack(anchor=tk.W, padx=14)

        # Confidence
        self._label_pair(parent, 'Confidence:', pady=(10, 0))
        self.conf_label = tk.Label(parent, text='—',
                                    bg=C_PANEL, fg='#424242',
                                    font=('Segoe UI', 12))
        self.conf_label.pack(anchor=tk.W, padx=14)
        self.conf_bar = ttk.Progressbar(parent, length=290,
                                         mode='determinate',
                                         style='Horizontal.TProgressbar')
        self.conf_bar.pack(padx=14, pady=4, fill=tk.X)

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
        self.status_var.set(
            'Model loaded  |  Ready' if self.model
            else f'Model not loaded — {self._model_error.splitlines()[0]}'
        )
        tk.Label(bar, textvariable=self.status_var,
                 bg=C_NAVY2, fg='#e8eaf6',
                 font=('Segoe UI', 9)).pack(side=tk.LEFT, padx=12, pady=4)

    # ── Chart ──────────────────────────────────────────────────────────────────

    def _init_chart(self):
        """Embed an empty matplotlib horizontal bar chart into the right panel."""
        self._fig = Figure(figsize=(3.1, 2.3), dpi=85, facecolor=C_PANEL)
        self._ax  = self._fig.add_subplot(111)
        self._ax.set_facecolor(C_PANEL)
        self._ax.barh(CLASS_NAMES, [0.0] * NUM_CLASSES, color=C_ACCENT)
        self._ax.set_xlim(0, 1)
        self._ax.tick_params(labelsize=7)
        self._ax.set_xlabel('Probability', fontsize=7)
        self._fig.tight_layout(pad=0.8)

        self._canvas = FigureCanvasTkAgg(self._fig, master=self.chart_frame)
        self._canvas.draw()
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _update_chart(self, probs):
        """Redraw the bar chart with new probability values."""
        self._ax.clear()
        colors = [C_GREEN if name in COMPLIANT else C_RED for name in CLASS_NAMES]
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
        """Validate model is ready, then launch prediction in a background thread."""
        if not self.model:
            messagebox.showwarning(
                'Model Not Loaded',
                f'No trained model found.\n\n{self._model_error}\n\nRun train_scratch.py first.',
            )
            return

        self.analyse_btn.config(state=tk.DISABLED, text='Analysing...')
        self.status_var.set('Running CNN inference...')
        self.root.update_idletasks()

        threading.Thread(target=self._predict_thread, daemon=True).start()

    def _predict_thread(self):
        """Background thread: preprocess image, run model, post result back to main thread."""
        try:
            img = keras_image.load_img(self.img_path, target_size=IMG_SIZE)
            arr = np.expand_dims(keras_image.img_to_array(img) / 255.0, axis=0)
            probs      = self.model.predict(arr, verbose=0)[0]
            pred_idx   = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx]) * 100
            self.root.after(0, self._display_result, pred_class, confidence, probs)
        except Exception as exc:
            self.root.after(0, self._analysis_error, str(exc))

    def _display_result(self, pred_class, confidence, probs):
        """Update all result widgets with the inference output (runs on main thread)."""
        compliant = pred_class in COMPLIANT

        if compliant:
            self.indicator_symbol.config(text='✔', fg=C_GREEN)
            self.indicator_text.config(text='COMPLIANT', fg=C_GREEN)
        else:
            self.indicator_symbol.config(text='✘', fg=C_RED)
            self.indicator_text.config(text='VIOLATION', fg=C_RED)

        self.class_label.config(text=pred_class)
        self.conf_label.config(text=f'{confidence:.1f}%')
        self.conf_bar['value'] = confidence
        self.rec_label.config(text=RECOMMENDATIONS.get(pred_class, ''))

        self._update_chart(probs)

        self.analyse_btn.config(state=tk.NORMAL, text='Analyse')
        self.status_var.set(
            f'Result: {pred_class}  |  Confidence: {confidence:.1f}%  |  '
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
        self.class_label.config(text='—')
        self.conf_label.config(text='—')
        self.conf_bar['value'] = 0
        self.rec_label.config(text='—')

        self._update_chart([0.0] * NUM_CLASSES)
        self.analyse_btn.config(state=tk.DISABLED)

        self.status_var.set(
            'Model loaded  |  Ready' if self.model
            else f'Model not loaded — {self._model_error.splitlines()[0]}'
        )


# ── Entry point ────────────────────────────────────────────────────────────────

NUM_CLASSES = len(CLASS_NAMES)


def main():
    """Launch the SiteGuard AI desktop application."""
    root = tk.Tk()
    SiteGuardApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
