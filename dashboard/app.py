"""Native desktop entry point: python -m dashboard.app."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import tkinter as tk
from tkinter import filedialog, ttk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.backend_bases import FigureCanvasBase
from dashboard import charts
from dashboard.query import NOISE_NAMES, load_image
from dashboard.service import DashboardService, open_service, Unavailable, Setting, METHODS, NAMES, ALL_METHODS, aggregate_accuracy

VIEWS = ['Stored memories', 'Live query', 'Retrieval walkthrough', 'Overview', 'Example inspector', 'Confusion matrices', 'Training', 'Memory geometry', 'Computational cost', 'Sensitivity']
METHOD_VIEWS = ('Stored memories', 'Retrieval walkthrough')


@dataclass
class ViewResult:
    figure: object = None
    table: object = None
    caption: str = ''
    index: int = 0
    count: int = 0
    detail: object = None


def prepare_view(service, view, setting, seed, digit, outcome, method, zoom, axis, index=0, memory_method='kmeans', query=None):
    """Worker calculations; no Tk calls or experiment writes."""
    if view == 'Live query':
        options = dict(query or {})
        preview_only = options.pop('preview_only', False)
        preview = service.preview_query(digit=digit, **options)
        if preview_only:
            return ViewResult(lambda: charts.query_preview(preview),
                caption='Noise preview only. Press Query all banks to compare the same input across all four methods.',
                index=preview['index'], count=preview['count'], detail=dict(preview=preview, result=None))
        result = service.query_memory(preview, seed, setting.k, setting.beta, setting.steps)
        return ViewResult(lambda: charts.live_query(result),
            caption='Same query across all banks · single-image correctness, not dataset accuracy.',
            index=preview['index'], count=preview['count'], detail=dict(preview=preview, result=result))
    if view == 'Training':
        history = service.training()
        return ViewResult(lambda: charts.training(history), history, 'Original learning curves; all saved seeds.')
    if view == 'Computational cost':
        costs = service.costs()
        return ViewResult(lambda: charts.costs(costs), costs, 'Main-capacity construction only; excludes shared CNN training and feature extraction. RSS sampling may miss brief peaks.')
    if setting is None:
        raise Unavailable('This view requires saved query inputs. Training and construction views may still be available.')
    if view == 'Stored memories':
        bank = service.memory_bank(seed, setting.k, memory_method)
        selected = [i for i, label in enumerate(bank['labels']) if digit is None or label == digit]
        table = pd.DataFrame([dict(memory_index=i, digit=int(bank['labels'][i]),
            stored_source_id=int(bank['source_ids'][i]), preview_source_id=int(bank['preview_source_ids'][i]),
            preview_type='center preview' if bank['proxy'] else 'actual exemplar',
            stored_vector_prediction=int(bank['predictions'][i])) for i in selected])
        return ViewResult(lambda: charts.memory_gallery(bank, digit), table,
            f'{NAMES[memory_method]} · seed {seed} · {len(selected)} memories shown. Click a thumbnail to inspect its actual 64D stored vector.\nK-means previews are nearby training images; the stored centers themselves are synthetic feature vectors.', detail=bank)
    if view == 'Retrieval walkthrough':
        matches = service.examples(seed, setting, digit=digit, outcome=outcome, method=method)
        if not len(matches): raise Unavailable('No images match this digit / outcome filter.')
        index = min(max(0, index), len(matches)-1)
        detail = service.retrieval(seed, setting, index=index, digit=digit, outcome=outcome,
                                   method=method, memory_method=memory_method)
        bank = detail['bank']
        table = pd.DataFrame(dict(memory_index=range(len(bank['labels'])), digit=bank['labels'],
            attention=detail['weights'], stored_source_id=bank['source_ids'], preview_source_id=bank['preview_source_ids']))
        return ViewResult(lambda: charts.retrieval_walkthrough(detail), table,
            f'{NAMES[memory_method]} · image {index+1} of {len(matches)} matches · test ID {detail["sample"]["source_id"]}. Switch method tabs to keep this exact image and noise.\nRead top to bottom: original/noisy input → attention to stored memories → actual retrieved vector → classifier prediction. Image previews are not reconstructions.',
            index, len(matches), detail)
    context = f'{setting.kind} {setting.level:g} · {setting.k} memories/digit · beta {setting.beta:g} · {setting.steps} steps'
    if view == 'Overview':
        rows = service.metrics(setting)
        current = rows[rows.kind.eq(setting.kind) & rows.level.eq(setting.level)]
        direct = current[current.method.eq('direct')][['seed', 'accuracy']].rename(columns={'accuracy': 'cnn_accuracy'})
        paired = current.merge(direct, on='seed', how='left', validate='many_to_one')
        paired['gain_pp'] = 100*(paired.accuracy-paired.cnn_accuracy)
        summary = aggregate_accuracy(current) if len(current) else pd.DataFrame()
        scores = ' | '.join(f'{NAMES[r.method]} {r.mean:.2%}' for r in summary.itertuples())
        return ViewResult(lambda: charts.accuracy(rows, zoom=zoom), paired,
            f'{context}\n{scores}\nCurve: {rows.attrs.get("family", setting.kind)}. All saved seeds; sample SD, not confidence intervals.')
    if view == 'Example inspector':
        kwargs = dict(digit=digit, outcome=outcome, method=method)
        matches = service.examples(seed, setting, **kwargs)
        if not len(matches): raise Unavailable('No images match this digit / outcome filter.')
        index = min(max(0, index), len(matches)-1)
        sample = service.example(seed, setting, index=index, **kwargs)
        table = pd.DataFrame([dict(method=m, prediction=sample['direct'] if m=='direct' else sample['methods'][m]['prediction'], true_digit=sample['label'], test_id=sample['source_id']) for m in ALL_METHODS])
        return ViewResult(lambda: charts.example(sample), table,
            f'Seed {seed} · image {index+1} of {len(matches)} matches · {context}\nK-means thumbnails are nearby training-image proxies. Other methods show actual selected exemplars.', index, len(matches))
    if view == 'Confusion matrices':
        matrices, paired = service.confusions(seed, setting)
        return ViewResult(lambda: charts.confusion(matrices), paired, f'Seed {seed} · {context}\nHelped = CNN wrong, memory correct. Harmed = CNN correct, memory wrong.')
    if view == 'Memory geometry':
        digit = 0 if digit is None else digit
        pca = service.geometry(seed, setting.k, digit)
        quality = None
        if setting.k == service.cfg['main_capacity']:
            try:
                quality = service.table('memory_quality_per_class.csv')
                quality = quality[quality.seed.eq(seed) & quality.label.eq(digit)]
            except Unavailable: pass
        return ViewResult(lambda: charts.geometry(pca), quality, f'Seed {seed} · digit {digit} · {setting.k} memories/digit. PCA uses the full class pool; at most 2,000 background points are drawn. A 2D view does not prove 64D coverage.')
    rows = service.metrics(setting, axis)
    return ViewResult(lambda: charts.accuracy(rows, axis, zoom), aggregate_accuracy(rows, axis), f'{context}\nComparison axis: {axis}; other settings fixed. All saved seeds. CNN is independent of capacity, beta and retrieval depth.')


class DashboardApp:
    def __init__(self, root, loader=open_service, *, auto_start=False):
        self.root, self.loader = root, loader
        self.service = self.applied = self.current_result = self.current_table = None
        self.canvas = self.toolbar = self.current_figure = None
        self.busy = self.closed = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hopfield-reader')
        self.messages = queue.Queue()
        self.controls = []
        self.detail_window = None
        self.paths_visible = self.focused = False
        self.advanced_visible = False
        self._restore_advanced = False
        self.live_image = None
        self.live_source_name = 'Uploaded image'
        self._query_photos = []
        self._query_sash = None
        self.sidebar_width = 260
        root.title('Hopfield Research Explorer')
        width = min(1360, max(900, root.winfo_screenwidth()-60))
        height = min(900, max(600, root.winfo_screenheight()-100))
        root.geometry(f'{width}x{height}'); root.minsize(900, 600)
        style = ttk.Style(root)
        if 'clam' in style.theme_names(): style.theme_use('clam')
        self._theme(style)
        self._build()
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.poll_id = root.after(80, self._poll)
        self.auto_id = root.after(250, self.auto_load) if auto_start else None

    @staticmethod
    def _theme(style):
        background, surface, ink, muted = '#f5f6f8', '#ffffff', '#1f2937', '#667085'
        style.configure('.', font=('Segoe UI', 10), background=background, foreground=ink)
        style.configure('TFrame', background=background)
        style.configure('Surface.TFrame', background=surface)
        style.configure('TLabel', background=background, foreground=ink)
        style.configure('Title.TLabel', font=('Segoe UI', 17, 'bold'))
        style.configure('Muted.TLabel', foreground=muted, font=('Segoe UI', 9))
        style.configure('Run.TLabel', foreground=muted, font=('Segoe UI', 9))
        style.configure('Filter.TLabel', foreground=muted, font=('Segoe UI', 9))
        style.configure('Caption.TLabel', background=surface, foreground=muted, font=('Segoe UI', 9))
        style.configure('TButton', padding=(10, 6), relief='flat')
        style.configure('Primary.TButton', foreground=surface, background='#245b82', padding=(14, 6))
        style.map('Primary.TButton', background=[('disabled', '#aebdca'), ('active', '#174565')],
                  foreground=[('disabled', '#f8fafc')])
        style.configure('TCombobox', padding=4, arrowsize=12)
        style.map('TCombobox', fieldbackground=[('readonly', surface)],
                  foreground=[('readonly', ink)], selectbackground=[('readonly', surface)],
                  selectforeground=[('readonly', ink)])
        style.configure('TNotebook', background=background, borderwidth=0, tabmargins=(0, 4, 0, 0))
        style.configure('TNotebook.Tab', padding=(16, 8), background=background, foreground=muted)
        style.map('TNotebook.Tab', background=[('selected', surface)], foreground=[('selected', ink)])
        style.configure('Card.TFrame', background=surface, relief='solid', borderwidth=1,
                        bordercolor='#e4e9f0', lightcolor='#e4e9f0', darkcolor='#e4e9f0')
        style.configure('Card.TLabel', background=surface, foreground=ink, font=('Segoe UI', 9))
        style.configure('CardMuted.TLabel', background=surface, foreground=muted, font=('Segoe UI', 9))
        style.configure('Overline.TLabel', background=surface, foreground='#7c8798', font=('Segoe UI', 8, 'bold'))
        style.configure('Query.TEntry', fieldbackground='#f8fafc', foreground=ink, padding=(8, 6),
                        borderwidth=1, bordercolor='#dce3ed', lightcolor='#dce3ed', darkcolor='#dce3ed')
        style.map('Query.TEntry', bordercolor=[('focus', '#6366f1')])
        style.configure('Query.TCombobox', fieldbackground='#f8fafc', background='#f8fafc', foreground=ink,
                        padding=(8, 6), arrowsize=11, borderwidth=1, bordercolor='#dce3ed',
                        lightcolor='#dce3ed', darkcolor='#dce3ed', arrowcolor='#7c8798')
        style.map('Query.TCombobox', fieldbackground=[('readonly', '#f8fafc')],
                  background=[('readonly', '#f8fafc')], bordercolor=[('focus', '#6366f1')],
                  selectbackground=[('readonly', '#f8fafc')], selectforeground=[('readonly', ink)])
        style.configure('Query.Primary.TButton', background='#4f46e5', foreground=surface,
                        padding=(18, 9), font=('Segoe UI', 10, 'bold'), borderwidth=0)
        style.map('Query.Primary.TButton', background=[('disabled', '#c7c7e0'), ('active', '#4338ca')],
                  foreground=[('disabled', '#f8fafc')])
        style.configure('Query.Secondary.TButton', background=surface, foreground='#475569',
                        padding=(12, 8), borderwidth=1, bordercolor='#dce3ed')
        style.map('Query.Secondary.TButton', background=[('active', '#eef2ff')])
        style.configure('Query.Link.TButton', background=background, foreground='#64748b',
                        padding=(3, 5), borderwidth=0, font=('Segoe UI', 9))
        style.map('Query.Link.TButton', foreground=[('active', '#4f46e5')])
        style.configure('Query.TCheckbutton', background=surface, foreground=muted, font=('Segoe UI', 9))
        style.configure('Query.Horizontal.TScale', troughcolor='#eef2f7', background='#6366f1',
                        bordercolor='#6366f1', lightcolor='#6366f1', darkcolor='#6366f1',
                        sliderlength=16, borderwidth=0)

    @staticmethod
    def _scrollable(parent, width=260):
        frame = ttk.Frame(parent)
        canvas = tk.Canvas(frame, width=width, highlightthickness=0)
        bar = ttk.Scrollbar(frame, orient='vertical', command=canvas.yview)
        bar.pack(side='right', fill='y'); canvas.pack(side='left', fill='both', expand=True)
        canvas.configure(yscrollcommand=bar.set)
        inner = ttk.Frame(canvas, padding=6)
        window = canvas.create_window((0, 0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
        return frame, canvas, inner

    def _build(self):
        self.root.configure(background='#f5f6f8')
        self.header = header = ttk.Frame(self.root, padding=(18, 12, 18, 8)); header.pack(fill='x')
        brand = ttk.Frame(header); brand.pack(side='left')
        ttk.Label(brand, text='Hopfield', style='Title.TLabel').pack(anchor='w')
        ttk.Label(brand, text='Frozen-memory research explorer', style='Muted.TLabel').pack(anchor='w', pady=(1, 0))
        self.header_actions = ttk.Frame(header); self.header_actions.pack(side='right')
        self.home_nav = ttk.Frame(header)
        self.home_button = ttk.Button(self.home_nav, text='Home', command=self.go_home)
        self.home_button.pack(side='left', padx=(12, 5))
        self.setup_button = ttk.Button(self.header_actions, text='Experiment', command=self.toggle_paths)
        self.setup_button.pack(side='left', padx=3)
        self.import_button = ttk.Button(self.header_actions, text='Import model…', command=self.import_query_bundle)
        self.import_button.pack(side='left', padx=3); self.controls.append(self.import_button)
        self.advanced_button = ttk.Button(self.header_actions, text='Advanced filters', command=self.toggle_advanced)
        self.advanced_button.pack(side='left', padx=3)
        self.focus_button = ttk.Button(self.header_actions, text='Focus plot', command=self.toggle_focus)
        self.focus_button.pack(side='left', padx=2)
        self.paths_panel = paths = ttk.LabelFrame(self.root, text='Saved experiment', padding=10)
        self.source = tk.StringVar(); self.data = tk.StringVar(value=str(ROOT/'data')); self.comparison = tk.StringVar()
        for row, (label, variable) in enumerate([('Source run / bundle', self.source), ('Legacy dataset directory', self.data), ('Comparison (optional)', self.comparison)]):
            ttk.Label(paths, text=label).grid(row=row, column=0, sticky='w', padx=(0, 10), pady=2)
            entry = ttk.Entry(paths, textvariable=variable); entry.grid(row=row, column=1, sticky='ew', pady=2)
            button = ttk.Button(paths, text='Browse…', command=lambda v=variable: self.browse(v)); button.grid(row=row, column=2, padx=6)
            self.controls.extend([entry, button])
        paths.columnconfigure(1, weight=1)
        self.allow_smoke = tk.BooleanVar(value=False)
        smoke = ttk.Checkbutton(paths, text='Allow smoke test artifacts (not research evidence)', variable=self.allow_smoke)
        smoke.grid(row=3, column=1, sticky='w'); self.controls.append(smoke)
        self.load_button = ttk.Button(paths, text='Load experiment', command=self.load)
        self.load_button.grid(row=0, column=3, rowspan=2, padx=8); self.controls.append(self.load_button)
        self.find_button = ttk.Button(paths, text='Find automatically', command=self.auto_load)
        self.find_button.grid(row=2, column=3, padx=8); self.controls.append(self.find_button)
        self.run_info = tk.StringVar(value='Saved experiments are found automatically. Experiment settings are optional.')
        self.view_controls = ttk.Frame(self.root, padding=(18, 5, 18, 10))
        self.view_controls.pack(fill='x')
        filters = self.view_controls
        for column in range(9): filters.columnconfigure(column, weight=1, uniform='filter')
        def compact(label, options, column, span=1):
            box = ttk.Frame(filters); box.grid(row=0, column=column, columnspan=span, sticky='ew', padx=(0, 10))
            ttk.Label(box, text=label, style='Filter.TLabel').pack(anchor='w', pady=(0, 4))
            combo = ttk.Combobox(box, values=options, state='readonly', width=8)
            combo.pack(fill='x')
            if options: combo.current(0)
            self.controls.append(combo)
            return combo
        self.view = compact('View', VIEWS, 0, 2)
        self.view.bind('<<ComboboxSelected>>', self._dependent_filters)
        self.condition = compact('Input condition', [], 2, 2)
        self.capacity = compact('Memories / digit', [], 4)
        self.beta = compact('Beta', [], 5)
        self.steps = compact('Reads', [], 6)
        self.seed = compact('Seed', [], 7)
        self.digit = compact('Class', ['All', *map(str, range(10))], 8)
        self.filter_vars = {}
        for name in ('view', 'capacity', 'beta', 'steps', 'seed', 'digit'):
            widget = getattr(self, name)
            variable = tk.StringVar(value=widget.get())
            widget.configure(textvariable=variable); self.filter_vars[name] = variable
        self.home_view = home_view = ttk.Combobox(self.home_nav, textvariable=self.filter_vars['view'], values=VIEWS, state='readonly', width=18)
        home_view.pack(side='left'); home_view.bind('<<ComboboxSelected>>', self._dependent_filters)
        self.controls.extend([home_view, self.home_button])
        self.dataset_group = ttk.Frame(header)
        ttk.Label(self.dataset_group, text='Model', style='Muted.TLabel').pack(side='left', padx=(0, 6))
        self.dataset_choice = tk.StringVar()
        self.dataset_combo = ttk.Combobox(self.dataset_group, textvariable=self.dataset_choice, state='readonly', width=23)
        self.dataset_combo.pack(side='left'); self.dataset_combo.bind('<<ComboboxSelected>>', self._dataset_changed)
        self.controls.append(self.dataset_combo)
        for combo in (self.condition, self.capacity, self.beta): combo.bind('<<ComboboxSelected>>', self._dependent_filters)
        self.run_label = ttk.Label(self.root, textvariable=self.run_info, style='Run.TLabel', padding=(18, 2, 18, 9), width=1)
        self.run_label.pack(fill='x')
        self.pane = pane = ttk.Panedwindow(self.root, orient='horizontal'); pane.pack(fill='both', expand=True, padx=12)
        self._build_query_controls()
        self.sidebar = sidebar = ttk.Frame(pane)
        filter_frame, _, filters = self._scrollable(sidebar)
        filter_frame.pack(fill='both', expand=True)
        ttk.Label(filters, text='Advanced filters', font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(4, 8))
        self.outcome = self._combo(filters, 'Example outcome', ['all', 'helped', 'harmed', 'wrong', 'both wrong'])
        self.method = self._combo(filters, 'Outcome filter method', [NAMES[m] for m in METHODS])
        self.axis = self._combo(filters, 'Sensitivity axis', ['Memory capacity', 'Beta', 'Retrieval steps'])
        self.zoom = tk.BooleanVar(value=False)
        zoom = ttk.Checkbutton(filters, text='Zoom accuracy axis', variable=self.zoom); zoom.pack(anchor='w', pady=8); self.controls.append(zoom)
        ttk.Label(filters, text='Change filters, then press Update view.\nSeed applies to individual examples.\nDigit All uses digit 0 for geometry.',
                  wraplength=220, style='Muted.TLabel').pack(anchor='w', pady=12)
        self.update_button = ttk.Button(self.header_actions, text='Update view', style='Primary.TButton', command=self.update_view)
        self.update_button.pack(side='left', padx=(12, 4)); self.controls.append(self.update_button)
        self.navigation = navigation = ttk.Frame(self.header_actions); navigation.pack(side='left', padx=2)
        self.previous_button = ttk.Button(navigation, text='← Previous', command=lambda: self.navigate(-1))
        self.next_button = ttk.Button(navigation, text='Next →', command=lambda: self.navigate(1))
        self.previous_button.pack(side='left', expand=True, fill='x'); self.next_button.pack(side='left', expand=True, fill='x')
        self.controls.extend([self.previous_button, self.next_button])
        chart_tab = ttk.Frame(pane, style='Surface.TFrame'); pane.add(chart_tab, weight=1)
        self.method_tabs = ttk.Notebook(chart_tab)
        for method in METHODS:
            self.method_tabs.add(ttk.Frame(self.method_tabs, height=1), text=NAMES[method])
        self.method_tabs.pack(fill='x')
        self.method_tabs.bind('<<NotebookTabChanged>>', self._method_changed)
        self.method_tabs.bind('<Button-1>', lambda e: 'break' if self.busy else None)
        self.method_tabs.bind('<KeyPress>', lambda e: 'break' if self.busy else None)
        self.caption = tk.StringVar(value='Load an experiment to compare accuracy, inspect memories and attention, and explore training, geometry and cost.')
        self.caption_label = ttk.Label(chart_tab, textvariable=self.caption, style='Caption.TLabel', wraplength=1000, padding=(12, 9))
        self.caption_label.pack(fill='x')
        self.caption_label.bind('<Configure>', lambda e: self.caption_label.configure(wraplength=max(200, e.width-16)))
        self.chart_container, self.chart_scroll, self.plot_frame = self._scrollable(chart_tab)
        self.chart_container.pack(fill='both', expand=True)
        self.live_results_header = ttk.Frame(chart_tab, style='Surface.TFrame', padding=(12, 6))
        ttk.Label(self.live_results_header, text='Memory results', style='Caption.TLabel', font=('Segoe UI', 12, 'bold')).pack(side='left')
        self.live_result_mode = tk.StringVar(value='Retrieved memories')
        mode = ttk.Combobox(self.live_results_header, textvariable=self.live_result_mode,
            values=['Retrieved memories', 'Attention', 'Output previews'], state='readonly', width=21)
        mode.pack(side='right'); mode.bind('<<ComboboxSelected>>', self._live_mode_changed); self.controls.append(mode)
        self.live_plot_frame = ttk.Frame(chart_tab, style='Surface.TFrame')
        footer = ttk.Frame(self.root, padding=(18, 7)); footer.pack(fill='x')
        self.status = tk.StringVar(value='Ready · read-only · CPU inference')
        ttk.Label(footer, textvariable=self.status, style='Muted.TLabel').pack(side='left', fill='x', expand=True)
        self.progress = ttk.Progressbar(footer, mode='indeterminate', length=160); self.progress.pack(side='right')
        self._navigation_state()

    def _build_query_controls(self):
        self.query_panel = ttk.Frame(self.pane, width=500)
        container, _, panel = self._scrollable(self.query_panel, width=480)
        container.pack(fill='both', expand=True)
        panel.configure(padding=(16, 10))
        ttk.Label(panel, text='Your query', font=('Segoe UI', 15, 'bold')).pack(anchor='w', pady=(0, 3))
        self.live_source_text = tk.StringVar(value='Test image · choose a class and sample below')
        ttk.Label(panel, textvariable=self.live_source_text, style='Muted.TLabel', wraplength=420).pack(anchor='w', pady=(0, 12))

        def card(title):
            shell = ttk.Frame(panel, style='Card.TFrame', padding=(12, 8))
            shell.pack(fill='x', pady=(0, 8))
            if title: ttk.Label(shell, text=title, style='Overline.TLabel').pack(anchor='w', pady=(0, 6))
            return shell

        def field(parent, title, variable, width=8, values=None):
            group = ttk.Frame(parent, style='Surface.TFrame')
            group.pack(side='left', anchor='n', padx=(0, 16))
            label = ttk.Label(group, text=title, style='CardMuted.TLabel'); label.pack(anchor='w', pady=(0, 4))
            widget = (ttk.Combobox(group, textvariable=variable, values=values, state='readonly', width=width, style='Query.TCombobox')
                      if values is not None else ttk.Entry(group, textvariable=variable, width=width, style='Query.TEntry'))
            widget.pack(anchor='w'); self.controls.append(widget)
            return widget, label

        previews = card('INPUT PREVIEW')
        images = ttk.Frame(previews, style='Surface.TFrame'); images.pack(fill='x')
        self.query_image_labels = []
        for name in ('Original', 'Noisy input'):
            group = ttk.Frame(images, style='Surface.TFrame'); group.pack(side='left', padx=(0, 18))
            ttk.Label(group, text=name, style='CardMuted.TLabel').pack(anchor='w', pady=(0, 5))
            label = ttk.Label(group, text='Choose an image', style='Card.TLabel', anchor='center')
            label.pack(); self.query_image_labels.append(label)
        self.live_input_info = tk.StringVar(value='Preview your image, then compare all four banks.')
        ttk.Label(previews, textvariable=self.live_input_info, wraplength=430,
                  style='CardMuted.TLabel').pack(anchor='w', pady=(9, 0))

        image_card = card('IMAGE')
        self.live_test_fields = ttk.Frame(image_card, style='Surface.TFrame'); self.live_test_fields.pack(anchor='w')
        self.live_index = tk.StringVar(value='0')
        self.live_sample_entry, _ = field(self.live_test_fields, 'Sample #', self.live_index, 7)
        self.live_class_combo, _ = field(self.live_test_fields, 'Class', self.filter_vars['digit'], 8, ['All', *map(str, range(10))])
        self.live_upload_fields = ttk.Frame(image_card, style='Surface.TFrame')
        self.live_label = tk.StringVar(value='Unknown')
        self.live_label_combo, _ = field(self.live_upload_fields, 'True class', self.live_label, 10, ['Unknown', *map(str, range(10))])
        source_actions = ttk.Frame(image_card, style='Surface.TFrame'); source_actions.pack(anchor='w', pady=(8, 0))
        for text, command in [('Upload image…', self.open_query_image), ('Use test image', self.use_test_query)]:
            button = ttk.Button(source_actions, text=text, command=command, style='Query.Secondary.TButton')
            button.pack(side='left', padx=(0, 8)); self.controls.append(button)

        noise_card = card('NOISE')
        noise_fields = ttk.Frame(noise_card, style='Surface.TFrame'); noise_fields.pack(anchor='w')
        self.live_noise = tk.StringVar(value='Gaussian')
        self.live_noise_combo, _ = field(noise_fields, 'Type', self.live_noise, 17, list(NOISE_NAMES))
        self.live_level = tk.StringVar(value='0.35')
        self.live_level_entry, self.live_amount_label = field(noise_fields, 'Std. deviation', self.live_level, 7)
        self._slider_syncing = False
        self.live_amount_slider = ttk.Scale(noise_card, from_=0, to=1, length=270,
            orient='horizontal', style='Query.Horizontal.TScale', command=self._slider_changed)
        self.live_amount_slider.pack(anchor='w', pady=(10, 1)); self.controls.append(self.live_amount_slider)
        self.live_noise_hint = tk.StringVar(value='Standard deviation on 0–1 pixel values.')
        ttk.Label(noise_card, textvariable=self.live_noise_hint, style='CardMuted.TLabel').pack(anchor='w')
        self._query_traces = [(self.live_level, self.live_level.trace_add('write', self._noise_entry_changed))]

        options_bar = ttk.Frame(panel); options_bar.pack(fill='x', pady=(0, 6))
        self.live_options_visible = False
        self.live_options_button = ttk.Button(options_bar, text='More options ▸', style='Query.Link.TButton', command=self.toggle_query_options)
        self.live_options_button.pack(side='left')
        self.live_read_summary = tk.StringVar(value='')
        ttk.Label(options_bar, textvariable=self.live_read_summary, style='Muted.TLabel').pack(side='left', padx=14)
        self.live_options = ttk.Frame(panel, style='Card.TFrame', padding=12)
        model = ttk.Frame(self.live_options, style='Surface.TFrame'); model.pack(anchor='w')
        self.live_model_combos = {}
        for name, title in [('capacity', 'Memories / digit'), ('beta', 'Beta'), ('steps', 'Reads'), ('seed', 'Model seed')]:
            combo, _ = field(model, title, self.filter_vars[name], 7, [])
            combo.bind('<<ComboboxSelected>>', self._dependent_filters); self.live_model_combos[name] = combo
        extra = ttk.Frame(self.live_options, style='Surface.TFrame'); extra.pack(anchor='w', pady=(10, 0))
        self.live_noise_seed = tk.StringVar(value='1729')
        field(extra, 'Noise seed', self.live_noise_seed, 10)
        self.live_invert = tk.BooleanVar(value=False)
        invert = ttk.Checkbutton(extra, text='Invert pixels', variable=self.live_invert, style='Query.TCheckbutton')
        invert.pack(side='left', anchor='s', pady=5); self.controls.append(invert)
        self.live_action_bar = ttk.Frame(self.query_panel, padding=(18, 10))
        self.live_action_bar.pack(side='bottom', fill='x')
        preview_button = ttk.Button(self.live_action_bar, text='Preview noise', style='Query.Secondary.TButton',
                                    command=lambda: self.update_view(preview_only=True))
        preview_button.pack(side='left'); self.controls.append(preview_button)
        self.live_query_button = ttk.Button(self.live_action_bar, text='Query all banks →', style='Query.Primary.TButton', command=self.update_view)
        self.live_query_button.pack(side='left', padx=(10, 0)); self.controls.append(self.live_query_button)
        for name in ('capacity', 'beta', 'steps', 'seed'):
            variable = self.filter_vars[name]
            self._query_traces.append((variable, variable.trace_add('write', self._read_summary_changed)))
        self.live_noise_combo.bind('<<ComboboxSelected>>', self._noise_changed)
        self._noise_entry_changed()

    def toggle_query_options(self):
        self.live_options_visible = not self.live_options_visible
        if self.live_options_visible:
            self.live_options.pack(fill='x', pady=(0, 9))
        else:
            self.live_options.pack_forget()
        self.live_options_button.configure(text='More options ▾' if self.live_options_visible else 'More options ▸')

    def _read_summary_changed(self, *args):
        k, beta, steps = (self.filter_vars[name].get() for name in ('capacity', 'beta', 'steps'))
        self.live_read_summary.set(f'{k} / digit  ·  β {beta}  ·  {steps} read(s)' if k and beta and steps else '')

    def _slider_changed(self, value):
        if self._slider_syncing: return
        amount = int(round(float(value))) if self.live_noise.get() == 'Occlusion' else round(float(value), 3)
        self.live_level.set(f'{amount:g}')

    def _noise_entry_changed(self, *args):
        try: value = float(self.live_level.get())
        except ValueError: return
        maximum = 28 if self.live_noise.get() == 'Occlusion' else 1
        if not 0 <= value <= maximum: return
        self._slider_syncing = True
        try: self.live_amount_slider.set(value)
        finally: self._slider_syncing = False

    def _sync_query_field_states(self):
        if self.live_image is None:
            self.live_upload_fields.pack_forget()
            self.live_test_fields.pack(anchor='w', before=self.live_test_fields.master.winfo_children()[-1])
        else:
            self.live_test_fields.pack_forget()
            self.live_upload_fields.pack(anchor='w', before=self.live_upload_fields.master.winfo_children()[-1])
        state = 'disabled' if self.busy or self.live_noise.get() == 'None' else 'normal'
        self.live_level_entry.configure(state=state); self.live_amount_slider.configure(state=state)

    def _noise_changed(self, event=None):
        defaults = {'Gaussian': ('Std. deviation', '0.35'),
                    'Salt & pepper': ('Replacement rate', '0.15'),
                    'Occlusion': ('Square side (pixels)', '10'), 'None': ('Amount', '0')}
        label, amount = defaults[self.live_noise.get()]
        self.live_amount_label.configure(text=label)
        self.live_amount_slider.configure(to=28 if self.live_noise.get() == 'Occlusion' else 1)
        self.live_level.set(amount)
        self.live_noise_hint.set({'Gaussian': 'Standard deviation on 0–1 pixel values.',
            'Salt & pepper': 'Fraction of pixels replaced with black or white.',
            'Occlusion': 'Side length of the black square, in pixels.', 'None': 'The original image is used unchanged.'}[self.live_noise.get()])
        self._sync_query_field_states()

    def _sync_query_panel(self):
        live = self.view.get() == 'Live query'
        if live and not self.focused:
            if str(self.sidebar) in self.pane.panes(): self.pane.forget(self.sidebar)
            if str(self.query_panel) not in self.pane.panes():
                self.pane.insert(0, self.query_panel, weight=1)
                self.root.update_idletasks()
                width = max(800, self.pane.winfo_width())
                self.pane.sashpos(0, self._query_sash or width//2)
        elif str(self.query_panel) in self.pane.panes():
            self._query_sash = self.pane.sashpos(0)
            self.pane.forget(self.query_panel)
        if live:
            self.view_controls.pack_forget()
            self.home_nav.pack(side='left', padx=4)
            self.advanced_button.pack_forget(); self.update_button.pack_forget()
            self.chart_container.pack_forget()
            self.live_results_header.pack(fill='x')
            self.live_plot_frame.pack(fill='both', expand=True)
        else:
            self.home_nav.pack_forget()
            self.live_results_header.pack_forget(); self.live_plot_frame.pack_forget()
            self.chart_container.pack(fill='both', expand=True)
            if not self.focused: self.view_controls.pack(fill='x', before=self.run_label)
            self.advanced_button.pack(side='left', padx=3, before=self.focus_button)
            self.update_button.pack(side='left', padx=(12, 4), before=self.navigation)
            if self.advanced_visible and not self.focused and str(self.sidebar) not in self.pane.panes():
                self.pane.insert(0, self.sidebar, weight=0); self.pane.sashpos(0, self.sidebar_width)
        self.update_button.configure(text='Query all banks' if live else 'Update view')

    def go_home(self):
        if self.focused: self.toggle_focus()
        self.view.set('Stored memories'); self._dependent_filters(); self.update_view()

    def _show_query_preview(self, preview, result):
        from PIL import Image, ImageTk
        size = max(90, min(120, (self.query_panel.winfo_width()-60)//2))
        self._query_photos = []
        for label, key in zip(self.query_image_labels, ('clean', 'noisy')):
            pixels = (preview[key].squeeze().clip(0, 1)*255).round().astype('uint8')
            photo = ImageTk.PhotoImage(Image.fromarray(pixels).resize((size, size), Image.Resampling.NEAREST), master=self.root)
            label.configure(image=photo, text=''); self._query_photos.append(photo)
        truth = 'Unknown' if preview['label'] is None else preview.get('label_name',str(preview['label']))
        self.live_source_text.set(f'{preview["source_name"]} · true class {truth}')
        summary = 'Preview ready · press Query all banks.'
        if result is not None:
            direct = result['direct']
            verdict = 'Label unknown' if direct['correct'] is None else 'Correct' if direct['correct'] else 'Wrong'
            summary = f'Direct CNN: {direct.get("prediction_name",direct["prediction"])} · {verdict} · head confidence {direct["confidence"]:.1%}'
        self.live_input_info.set(summary)

    def _live_mode_changed(self, event=None):
        if self.busy or not self.applied or self.applied['view'] != 'Live query' or self.current_result is None: return
        old = self.current_result
        self._display(ViewResult(caption=old.caption, index=old.index, count=old.count, detail=old.detail))

    def open_query_image(self):
        path = filedialog.askopenfilename(parent=self.root, title='Choose a digit image',
            filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('All files', '*.*')])
        if not path: return
        try: image = load_image(path)
        except Exception as error:
            self.caption.set(f'Cannot open query image: {error}'); return
        self.live_image = image; self.live_source_name = Path(path).name
        self.live_label.set('Unknown'); self.live_index.set('0'); self.live_invert.set(False)
        self.live_source_text.set(f'{self.live_source_name} · grayscale, fitted to 28 × 28 · set its label if known')
        self.update_view(preview_only=True)

    def use_test_query(self):
        self.live_image = None; self.live_index.set('0'); self.live_invert.set(False)
        self.live_source_text.set('Test image · use Class and Sample # to choose an input')
        self.update_view(preview_only=True)

    def _query_options(self):
        return dict(index=int(self.live_index.get()), image=None if self.live_image is None else self.live_image.copy(),
            label=self._class_id(self.live_label.get()),
            source_name=self.live_source_name, kind=NOISE_NAMES[self.live_noise.get()],
            level=float(self.live_level.get()), noise_seed=int(self.live_noise_seed.get()), invert=self.live_invert.get())

    @staticmethod
    def _class_id(value):
        return None if value in ('All','Unknown','') else int(value.split(' · ',1)[0])

    def _refresh_dataset_catalog(self):
        from dashboard.discovery import bundle_catalog
        self.dataset_lookup = {entry['label']:entry['path'] for entry in bundle_catalog(ROOT)}
        current = next((label for label,path in self.dataset_lookup.items() if self.service is not None and path==self.service.source), None)
        if self.service is not None and current is None:
            current = f'{getattr(self.service,"dataset_name","MNIST")} · saved run'
            self.dataset_lookup[current] = self.service.source
        self.dataset_combo['values'] = list(self.dataset_lookup)
        if current: self.dataset_choice.set(current)
        self.dataset_group.pack(side='left', padx=(12, 0))

    def _dataset_changed(self, event=None):
        if self.busy: return
        path = self.dataset_lookup.get(self.dataset_choice.get())
        if path is None: return
        self.source.set(str(path)); self.comparison.set('')
        self.service = self.applied = None; self._clear_view()
        self.live_image = None; self.live_index.set('0'); self.live_label.set('Unknown'); self.digit.set('All')
        data_dir = self.data.get()
        self._submit(lambda:self.loader(path, data_dir, None, allow_smoke=True), self._loaded)

    def import_query_bundle(self):
        if self.busy: return
        path = filedialog.askopenfilename(parent=self.root, title='Import a server-trained model bundle', filetypes=[('Query bundle ZIP','*.zip')])
        if not path: return
        from hopfieldpc.bundles import import_bundle
        self._submit(lambda:import_bundle(path, ROOT/'bundles'), self._bundle_imported)

    def _bundle_imported(self, path):
        self.source.set(str(path)); self.comparison.set('')
        self.service = self.applied = None; self._clear_view()
        self.live_image = None; self.live_index.set('0'); self.live_label.set('Unknown'); self.digit.set('All')
        data_dir = self.data.get()
        self._submit(lambda:self.loader(path, data_dir, None, allow_smoke=True), self._loaded)

    def toggle_paths(self):
        self._show_paths(not self.paths_visible)

    def _show_paths(self, visible):
        if visible and self.focused: self.toggle_focus()
        self.paths_visible = visible
        if visible:
            anchor = self.view_controls if self.view_controls.winfo_manager() else self.run_label if self.run_label.winfo_manager() else self.pane
            self.paths_panel.pack(fill='x', padx=18, pady=(0, 8), before=anchor)
        else:
            self.paths_panel.pack_forget()
        self.setup_button.configure(text='Hide experiment' if visible else 'Experiment')

    def toggle_advanced(self):
        if self.focused: self.toggle_focus()
        self.advanced_visible = not self.advanced_visible
        if self.advanced_visible:
            self.pane.insert(0, self.sidebar, weight=0)
            self.pane.sashpos(0, 250)
        elif str(self.sidebar) in self.pane.panes():
            self.pane.forget(self.sidebar)
        self.advanced_button.configure(text='Hide advanced' if self.advanced_visible else 'Advanced filters')

    def toggle_focus(self):
        self.focused = not self.focused
        if self.focused:
            self._show_paths(False)
            self._restore_advanced = self.advanced_visible
            if str(self.sidebar) in self.pane.panes():
                self.sidebar_width = self.pane.sashpos(0)
                self.pane.forget(self.sidebar)
            self.view_controls.pack_forget()
            self.run_label.pack_forget()
            self.caption_label.pack_forget()
        else:
            if self._restore_advanced:
                self.pane.insert(0, self.sidebar, weight=0)
                self.pane.sashpos(0, max(180, self.sidebar_width))
            self.view_controls.pack(fill='x', before=self.pane)
            self.run_label.pack(fill='x', before=self.pane)
            self.caption_label.pack(fill='x', before=self.live_results_header if self.view.get() == 'Live query' else self.chart_container)
        self.focus_button.configure(text='Show controls' if self.focused else 'Focus plot')
        self._sync_query_panel()

    def _combo(self, parent, label, options):
        ttk.Label(parent, text=label).pack(anchor='w', pady=(8, 2))
        combo = ttk.Combobox(parent, values=options, state='readonly', width=28); combo.pack(fill='x')
        if options: combo.current(0)
        self.controls.append(combo)
        return combo

    def browse(self, variable):
        path = filedialog.askdirectory(parent=self.root, title='Choose saved artifact directory')
        if path: variable.set(path)

    def _set_busy(self, busy):
        self.busy = busy
        for widget in self.controls: widget.configure(state='disabled' if busy else 'readonly' if isinstance(widget, ttk.Combobox) else 'normal')
        self._sync_query_field_states()
        if busy: self.progress.start(12)
        else: self.progress.stop(); self._navigation_state()

    def _submit(self, work, callback):
        if self.busy or self.closed: return
        self._set_busy(True); self.status.set('Working… reading saved artifacts / frozen inference. No training.')
        def run():
            try: self.messages.put((callback, work(), None))
            except Exception as error: self.messages.put((callback, None, error))
        self.executor.submit(run)

    def _poll(self):
        if self.closed: return
        try: callback, result, error = self.messages.get_nowait()
        except queue.Empty: pass
        else:
            self._set_busy(False)
            if error is not None:
                self._clear_view()
                self.caption.set(f'Unavailable: {error}' if isinstance(error, (Unavailable, FileNotFoundError)) else f'Cannot display safely: {error}')
                self.status.set('No results substituted. Check saved paths, settings and the original runtime version.')
                if self.service is None: self.run_info.set('Experiment was not loaded.')
            else:
                try: callback(result)
                except Exception as error:
                    self._clear_view(); self.caption.set(f'Cannot display safely: {error}'); self.status.set('View could not be displayed.')
        self.poll_id = self.root.after(80, self._poll)

    def load(self):
        if self.busy: return
        source, data, comparison, smoke = self.source.get(), self.data.get(), self.comparison.get(), self.allow_smoke.get()
        self.service = self.applied = None; self._clear_view(); self.run_info.set('Loading selected experiment…')
        self._submit(lambda: self.loader(source, data, comparison or None, allow_smoke=smoke), self._loaded)

    def auto_load(self):
        from dashboard.discovery import find_and_load
        self.auto_id = None
        if self.busy or self.closed: return
        self.service = self.applied = None
        self._clear_view()
        self.run_info.set('Finding imported models and saved experiments…')
        self._submit(lambda: find_and_load(loader=self.loader), self._auto_loaded)

    def _auto_loaded(self, selection):
        self.source.set(str(selection.source))
        self.data.set(str(selection.data))
        self.comparison.set(str(selection.comparison or ''))
        self.allow_smoke.set(selection.service.cfg['profile'].startswith('smoke'))
        self._loaded(selection.service)

    @staticmethod
    def _choose(combo, options, preferred=None):
        options = list(map(str, options)); current = str(preferred) if preferred is not None else combo.get()
        combo['values'] = options; combo.set(current if current in options else options[0] if options else '')

    def _loaded(self, service):
        self.service = service; cfg = service.cfg
        names = getattr(service, 'class_names', [str(i) for i in range(10)])
        choices = [str(i) if str(i)==name else f'{i} · {name}' for i,name in enumerate(names)]
        self._choose(self.digit, ['All', *choices], 'All')
        self.live_class_combo['values'] = ['All', *choices]
        self.live_label_combo['values'] = ['Unknown', *choices]
        self.live_class_combo.configure(width=18 if any(name!=str(i) for i,name in enumerate(names)) else 8)
        self.live_label_combo.configure(width=18 if any(name!=str(i) for i,name in enumerate(names)) else 10)
        allowed = getattr(service, 'supported_views', VIEWS)
        self._choose(self.view, allowed, 'Live query' if hasattr(service,'bundle') else None)
        self.home_view['values'] = allowed
        self._refresh_dataset_catalog()
        warning = ' · SMOKE TEST — not research evidence' if cfg['profile'].startswith('smoke') else ''
        self.root.title('Hopfield Research Explorer' + (' — SMOKE TEST' if warning else ''))
        self.run_info.set(f'{getattr(service,"dataset_name","MNIST")} · {cfg["profile"]} · {cfg["epochs"]} epochs · seeds {cfg["seeds"]} · {service.source.name}{warning}')
        self.condition_lookup = {f'{kind} {level:g}': (kind, level) for kind, level in sorted({(s.kind, s.level) for s in service.settings})}
        self._choose(self.condition, self.condition_lookup); self._choose(self.seed, cfg['seeds'])
        self._show_paths(False)
        self._dependent_filters(); self.update_view()

    def _dependent_filters(self, event=None):
        self._sync_query_panel()
        if self.service is None: return
        if self.view.get() == 'Live query':
            self._choose(self.condition, ['Live image noise'])
            capacity = self.capacity.get()
            self._choose(self.capacity, self.service.capacities,
                         self.service.cfg['main_capacity'] if capacity not in list(map(str, self.service.capacities)) else None)
            beta = self.beta.get()
            betas = sorted(set([.5, 2., 5., 10., 20., 50., 100., 200., *map(float, self.service.cfg['betas'])]))
            self._choose(self.beta, betas, float(self.service.cfg['main_beta']) if beta not in list(map(str, betas)) else None)
            self._choose(self.steps, [1, 2, 3])
            for name, combo in self.live_model_combos.items(): combo['values'] = getattr(self, name)['values']
            return
        self._choose(self.condition, getattr(self, 'condition_lookup', {}))
        condition = getattr(self, 'condition_lookup', {}).get(self.condition.get())
        options = [s for s in self.service.settings if (s.kind, s.level)==condition]
        if self.view.get() == 'Stored memories':
            self._choose(self.capacity, self.service.capacities, self.service.cfg['main_capacity'] if event is None else None)
            self._choose(self.beta, [float(self.service.cfg['main_beta'])])
            self._choose(self.steps, [1])
            return
        reset_k = event is None or event.widget is self.condition
        self._choose(self.capacity, sorted({s.k for s in options}), self.service.cfg['main_capacity'] if reset_k else None)
        options = [s for s in options if str(s.k)==self.capacity.get()]
        reset_beta = event is None or event.widget in (self.condition, self.capacity)
        self._choose(self.beta, sorted({s.beta for s in options}), float(self.service.cfg['main_beta']) if reset_beta else None)
        options = [s for s in options if str(s.beta)==self.beta.get()]
        self._choose(self.steps, sorted({s.steps for s in options}))

    def _selection(self):
        if self.service is None: raise Unavailable('Load a saved experiment first.')
        condition = getattr(self, 'condition_lookup', {}).get(self.condition.get())
        setting = next((s for s in self.service.settings if (s.kind, s.level)==condition and str(s.k)==self.capacity.get() and str(s.beta)==self.beta.get() and str(s.steps)==self.steps.get()), None)
        if self.view.get() == 'Live query':
            setting = Setting('live', 0., int(self.capacity.get()), float(self.beta.get()), int(self.steps.get()))
        elif self.view.get() == 'Stored memories' and self.capacity.get():
            kind, level = condition or ('clean', 0.)
            setting = Setting(kind, level, int(self.capacity.get()), float(self.beta.get()), 1)
        return dict(service=self.service, view=self.view.get(), setting=setting, seed=int(self.seed.get()),
            digit=self._class_id(self.digit.get()), outcome=self.outcome.get(),
            method=next(m for m in METHODS if NAMES[m]==self.method.get()), zoom=self.zoom.get(),
            axis={'Memory capacity':'k', 'Beta':'beta', 'Retrieval steps':'steps'}[self.axis.get()],
            memory_method=METHODS[self.method_tabs.index(self.method_tabs.select())],
            query=self._query_options() if self.view.get() == 'Live query' else None)

    def _method_changed(self, event=None):
        if self.busy or not self.applied or self.applied['view'] not in METHOD_VIEWS: return
        selected = METHODS[self.method_tabs.index(self.method_tabs.select())]
        if selected == self.applied.get('memory_method'): return
        # Use the applied query and index, not any pending edits in the sidebar.
        self.applied = dict(self.applied, memory_method=selected)
        selection = self.applied.copy()
        index = self.current_result.index if self.current_result else 0
        self._submit(lambda: prepare_view(**selection, index=index), self._display)

    def update_view(self, preview_only=False):
        if self.busy: return
        try: selection = self._selection()
        except Exception as error: self.caption.set(str(error)); return
        if selection['view'] == 'Live query': selection['query']['preview_only'] = preview_only
        self.applied = selection
        self._submit(lambda: prepare_view(**selection), self._display)

    def navigate(self, offset):
        if self.busy or self.applied is None or self.current_result is None: return
        selection = self.applied.copy(); index = self.current_result.index + offset
        if selection['view'] == 'Live query':
            selection['query'] = dict(selection['query'], index=index)
            self.applied = selection
        self._submit(lambda: prepare_view(**selection, index=index), self._display)

    def _clear_view(self):
        # Detach toolbar callbacks before destroying its Tk buttons. Figure.clear
        # otherwise tries to update an already destroyed Back/Forward button.
        if self.canvas is not None:
            pending = getattr(self.canvas, '_idle_draw_id', None)
            if pending is not None:
                self.canvas.get_tk_widget().after_cancel(pending)
                self.canvas._idle_draw_id = None
            self.canvas.toolbar = None
        if self.current_figure is not None: self.current_figure.clear()
        if self.current_figure is not None:
            # Break Figure -> Tk canvas cycles on the UI thread. Otherwise a
            # later worker-side collection can try to free Tcl images off-thread.
            FigureCanvasBase(self.current_figure)
        for frame in (self.plot_frame, self.live_plot_frame):
            for child in frame.winfo_children(): child.destroy()
        if self.toolbar is not None:
            # Tk widget -> toolbar -> child widget cycles must be released here,
            # rather than by a later garbage collection in the inference worker.
            self.toolbar._buttons.clear()
            self.toolbar._message_label = None
        self.current_figure = self.canvas = self.toolbar = None
        self.current_result = self.current_table = None
        self._navigation_state()

    def _display(self, result):
        self._clear_view(); self.current_result = result; self.caption.set(result.caption)
        self._sync_query_panel()
        live = self.applied and self.applied['view'] == 'Live query'
        if live:
            self._show_query_preview(result.detail['preview'], result.detail['result'])
            data = result.detail['result']
            result.figure = (lambda: charts.live_query(data, self.live_result_mode.get())) if data is not None else None
            if data is None:
                ttk.Label(self.live_plot_frame, text='Your noisy query is ready.\n\nPress Query all banks on the left to compare the retrieved digits.',
                          style='Caption.TLabel', justify='center', anchor='center').pack(fill='both', expand=True)
        # Matplotlib and Tk rendering both belong on the UI thread. Workers
        # return data and a draw factory, never figures with GUI-owned objects.
        if callable(result.figure): result.figure = result.figure()
        if result.figure is not None: charts.polish(result.figure)
        if self.applied and self.applied['view'] in METHOD_VIEWS:
            before = self.chart_container if self.focused else self.caption_label
            self.method_tabs.pack(fill='x', before=before)
        else:
            self.method_tabs.pack_forget()
        if result.figure is not None:
            self.current_figure = result.figure
            target = self.live_plot_frame if live else self.plot_frame
            self.canvas = FigureCanvasTkAgg(result.figure, master=target)
            self.toolbar = NavigationToolbar2Tk(self.canvas, target, pack_toolbar=False); self.toolbar.pack(fill='x')
            self.canvas.get_tk_widget().pack(fill='both' if live else 'x', expand=True); self.canvas.draw()
            if hasattr(result.figure, 'memory_axes'):
                self.canvas.mpl_connect('button_press_event', self._memory_clicked)
        self.current_table = result.table
        if self.applied and self.applied['view'] == 'Live query': self.live_index.set(str(result.index))
        self.chart_scroll.yview_moveto(0)
        self.status.set('Ready · toolbar: pan, zoom, save figure')
        self._navigation_state()

    def _memory_clicked(self, event):
        if self.busy or not self.current_result or not hasattr(self.current_figure, 'memory_axes'): return
        if self.toolbar is not None and self.toolbar.mode: return
        index = self.current_figure.memory_axes.get(event.inaxes)
        if index is not None: self._memory_details(index)

    def _memory_details(self, index):
        bank = self.current_result.detail
        if self.detail_window is not None and self.detail_window.winfo_exists():
            self.detail_window.destroy()
        window = tk.Toplevel(self.root); self.detail_window = window
        window.title(f'{NAMES[bank["method"]]} · memory #{index}')
        window.geometry('850x520')
        label = 'Synthetic center: preview image is not the stored vector.' if bank['proxy'] else 'Actual stored training exemplar.'
        ttk.Label(window, text=f'{label}\nStored-vector classifier prediction: {bank["predictions"][index]} · memory digit: {bank["labels"][index]}', padding=10).pack(fill='x')
        fig = charts.memory_detail(bank, index)
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill='both', expand=True); canvas.draw()
        window.figure_canvas = canvas
        return window

    def _navigation_state(self):
        result = self.current_result
        self.previous_button.configure(state='normal' if not self.busy and result and result.count and result.index>0 else 'disabled')
        self.next_button.configure(state='normal' if not self.busy and result and result.count and result.index<result.count-1 else 'disabled')

    def close(self):
        self.closed = True; self.root.after_cancel(self.poll_id)
        if self.auto_id is not None: self.root.after_cancel(self.auto_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self._clear_view()
        self._query_photos.clear()
        for variable, trace in self._query_traces: variable.trace_remove('write', trace)
        self._query_traces.clear()
        self.root.destroy()


def main():
    root = tk.Tk(); DashboardApp(root, auto_start=True); root.mainloop()


if __name__ == '__main__':
    main()
