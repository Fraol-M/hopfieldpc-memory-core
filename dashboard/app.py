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
from benchmarks.placements import LAYER_NAMES
from dashboard.query import NOISE_NAMES, load_image
from dashboard.service import DashboardService, open_service, Unavailable, Setting, METHODS, NAMES, ALL_METHODS, aggregate_accuracy

VIEWS = ['Stored memories', 'Live query', 'Retrieval walkthrough', 'Overview', 'Example inspector', 'Confusion matrices', 'Training', 'Memory geometry', 'Computational cost', 'Sensitivity']
METHOD_VIEWS = ('Stored memories', 'Retrieval walkthrough')
EXAMPLE_VIEWS = ('Retrieval walkthrough', 'Example inspector')
TABS = {'Live query': 'Live query', 'Stored memories': 'Memories', 'Overview': 'Accuracy', 'Recall': 'Recall',
        'Training': 'Training', 'Computational cost': 'Build costs'}
PLACEMENTS = {'All layers': 'all', **{name: layer for layer, name in LAYER_NAMES.items()}}


@dataclass
class ViewResult:
    figure: object = None
    table: object = None
    caption: str = ''
    index: int = 0
    count: int = 0
    detail: object = None


def prepare_view(service, view, setting, seed, digit, outcome, method, zoom, axis, index=0, memory_method='kmeans', query=None, layer='L8'):
    """Worker calculations; no Tk calls or experiment writes."""
    multi = getattr(service, 'multilayer', False)
    if view == 'Live query':
        options = dict(query or {})
        preview_only = options.pop('preview_only', False)
        preview = service.preview_query(digit=digit, **options)
        if preview_only:
            return ViewResult(lambda: charts.query_preview(preview),
                caption='Noise preview only. Press Query all banks to compare the same input across all four methods.',
                index=preview['index'], count=preview['count'], detail=dict(preview=preview, result=None))
        args = (preview, seed, setting.k, setting.beta, setting.steps)
        result = service.query_layers(*args, layer) if multi else service.query_memory(*args)
        return ViewResult(lambda: charts.live_query(result),
            caption='Same query across all banks · single-image correctness, not dataset accuracy.',
            index=preview['index'], count=preview['count'], detail=dict(preview=preview, result=result))
    if view == 'Training':
        history = service.training()
        epochs = int(history.epoch.max())
        return ViewResult(lambda: charts.training(history), history,
                          f'{epochs} training epochs. Validation accuracy uses clean images.')
    if view == 'Computational cost':
        costs = service.costs()
        if multi:
            if layer != 'all':
                costs = costs[costs.layer.eq(layer)]
            return ViewResult(lambda: charts.layer_costs(costs), costs,
                'Server measurements per seed. L1 and L5 use class batches. L8 build costs come from the original CPU run. Latency includes the CNN.')
        return ViewResult(lambda: charts.costs(costs), costs,
                          'Time and memory used to build each bank after training. Peak RAM is sampled.')
    if setting is None:
        raise Unavailable('This view requires saved query inputs. Training and construction views may still be available.')
    if view == 'Stored memories':
        bank = (service.memory_bank(seed, setting.k, memory_method, layer) if multi
                else service.memory_bank(seed, setting.k, memory_method))
        selected = [i for i, label in enumerate(bank['labels']) if digit is None or label == digit]
        table = pd.DataFrame([dict(memory_index=i, digit=int(bank['labels'][i]),
            stored_source_id=int(bank['source_ids'][i]), preview_source_id=int(bank['preview_source_ids'][i]),
            preview_type='center preview' if bank['proxy'] else 'actual exemplar',
            stored_vector_prediction=int(bank['predictions'][i])) for i in selected])
        description = 'K-means shows the training image nearest each center.' if bank['proxy'] else 'Each image is a stored example.'
        return ViewResult(lambda: charts.memory_gallery(bank, digit), table,
            f'{len(selected)} memories. {description} Select an image to inspect its {bank["values"].shape[1]:,} features.', detail=bank)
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
        if multi and layer == 'all':
            rows = service.rows
            selected = rows[rows.kind.eq(setting.kind) & rows.level.eq(setting.level)].copy()
            direct = selected[selected.method.eq('direct')].accuracy.item()
            selected['gain_pp'] = (selected.accuracy-direct) * 100
            return ViewResult(lambda: charts.layer_accuracy(selected, direct), selected,
                f'Direct CNN {direct:.2%}   /   {int(selected.n.iloc[0]):,} test images   /   β {setting.beta:g}   /   one read. Choose one layer for a noise curve.')
        rows = service.metrics(setting, layer=layer) if multi else service.metrics(setting)
        current = rows[rows.kind.eq(setting.kind) & rows.level.eq(setting.level)]
        direct = current[current.method.eq('direct')][['seed', 'accuracy']].rename(columns={'accuracy': 'cnn_accuracy'})
        paired = current.merge(direct, on='seed', how='left', validate='many_to_one')
        paired['gain_pp'] = 100*(paired.accuracy-paired.cnn_accuracy)
        summary = aggregate_accuracy(current) if len(current) else pd.DataFrame()
        scores = ' | '.join(f'{NAMES[r.method]} {r.mean:.2%}' for r in summary.itertuples())
        return ViewResult(lambda: charts.accuracy(rows, zoom=zoom), paired, scores)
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
        self.recall_report = self.recall_folder = None
        self.preview_id = None
        self._syncing = False
        self.live_image = None
        self.live_source_name = 'Uploaded image'
        self._query_photos = []
        self._query_sash = None
        self.sidebar_width = 260
        root.title('Hopfield Research Explorer')
        width = min(1360, max(900, root.winfo_screenwidth()-48))
        height = min(900, max(600, root.winfo_screenheight()-84))
        root.geometry(f'{width}x{height}'); root.minsize(900, 600)
        if sys.platform == 'win32' and root.winfo_screenheight() <= 800:
            root.state('zoomed')
        style = ttk.Style(root)
        if 'clam' in style.theme_names(): style.theme_use('clam')
        self._theme(style)
        self._build()
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.poll_id = root.after(80, self._poll)
        self.auto_id = root.after(250, self.auto_load) if auto_start else None

    @staticmethod
    def _theme(style):
        background, surface, ink, muted = '#f3f5f9', '#ffffff', '#17233c', '#596982'
        style.configure('.', font=('Segoe UI', 10), background=background, foreground=ink)
        style.configure('TFrame', background=background)
        style.configure('Surface.TFrame', background=surface)
        style.configure('TLabel', background=background, foreground=ink)
        style.configure('Title.TLabel', background=surface, font=('Segoe UI', 15, 'bold'))
        style.configure('Section.TLabel', background=surface, font=('Segoe UI', 12, 'bold'))
        style.configure('Muted.TLabel', foreground=muted, font=('Segoe UI', 9))
        style.configure('Caption.TLabel', background=surface, foreground=muted, font=('Segoe UI', 10))
        style.configure('TButton', padding=(10, 6), relief='flat', width=0)
        style.configure('Nav.TButton', background=surface, foreground=muted, font=('Segoe UI', 10, 'bold'),
                        padding=(11, 8), borderwidth=0)
        style.map('Nav.TButton', background=[('active', '#f2f5fb')], foreground=[('active', ink)])
        style.configure('Selected.Nav.TButton', foreground='#4539c6', background='#eeedff')
        style.map('Selected.Nav.TButton', background=[('active', '#e7e5ff')], foreground=[('active', '#4539c6')])
        style.configure('TMenubutton', background=surface, foreground=muted, width=0, arrowsize=6,
                        relief='flat', borderwidth=0, padding=(7, 6))
        style.map('TMenubutton', background=[('active', background)])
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
        style.configure('Action.TButton', background=surface, foreground='#4f46e5',
                        padding=(6, 4), borderwidth=0, font=('Segoe UI', 10, 'bold'))
        style.map('Action.TButton', background=[('active', '#eeedff')])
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
        canvas = tk.Canvas(frame, width=width, highlightthickness=0, background='#f3f5f9')
        bar = ttk.Scrollbar(frame, orient='vertical', command=canvas.yview)
        canvas.pack(side='left', fill='both', expand=True)

        def scroll_range(first, last):
            if float(first) <= 0 and float(last) >= 1:
                bar.pack_forget()
            elif not bar.winfo_manager():
                bar.pack(side='right', fill='y', before=canvas)
            bar.set(first, last)

        canvas.configure(yscrollcommand=scroll_range)
        inner = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
        return frame, canvas, inner

    def _build_header(self):
        self.header = header = ttk.Frame(self.root, style='Surface.TFrame', padding=(16, 10))
        header.pack(fill='x')
        mark = tk.Canvas(header, width=29, height=30, background='white', highlightthickness=0)
        mark.pack(side='left', padx=(0, 7))
        for x, y in [(5, 7), (5, 23), (24, 7), (24, 23)]:
            mark.create_line(x, y, 14, 15, fill='#867cf0', width=2)
            mark.create_oval(x-3, y-3, x+3, y+3, fill='#5247df', outline='')
        mark.create_oval(10, 11, 18, 19, fill='#5247df', outline='')
        ttk.Label(header, text='Hopfield', style='Title.TLabel').pack(side='left')
        self.menu_button = ttk.Menubutton(header, text='Menu')
        self.menu_button.pack(side='right', padx=(10, 0))
        menu = tk.Menu(self.menu_button, tearoff=False)
        self.menu_button.configure(menu=menu)
        self.controls.append(self.menu_button)
        menu.add_command(label='Import model ZIP…', command=self.import_query_bundle)
        menu.add_command(label='Open recall results…', command=self._choose_recall_folder)
        menu.add_command(label='Find models automatically', command=self.auto_load)
        menu.add_command(label='Open saved run…', command=self.toggle_paths)
        menu.add_separator()
        self.focus_mode = tk.BooleanVar(value=False)
        self.show_tools = tk.BooleanVar(value=False)
        menu.add_checkbutton(label='Focus plot', variable=self.focus_mode, command=self.toggle_focus)
        menu.add_checkbutton(label='Show plot tools', variable=self.show_tools, command=self._sync_toolbar)
        menu.add_command(label='Save plot…', command=self._save_plot)
        self.dataset_group = ttk.Frame(header, style='Surface.TFrame')
        ttk.Label(self.dataset_group, text='Model', style='CardMuted.TLabel').pack(side='left', padx=(0, 8))
        self.dataset_choice = tk.StringVar()
        self.dataset_combo = ttk.Combobox(self.dataset_group, textvariable=self.dataset_choice,
            state='readonly', width=30, style='Query.TCombobox')
        self.dataset_combo.pack(side='left')
        self.dataset_combo.bind('<<ComboboxSelected>>', self._dataset_changed)
        self.controls.append(self.dataset_combo)
        self.layer_box = ttk.Frame(header, style='Surface.TFrame')
        self.layer = ttk.Combobox(self.layer_box, state='readonly', width=14, style='Query.TCombobox',
                                  values=list(PLACEMENTS))
        self.layer.current(0)
        self.layer.pack(side='left', padx=(0, 12))
        self.controls.append(self.layer)
        self.layer.bind('<<ComboboxSelected>>', self._layer_changed)
        self.home_nav = ttk.Frame(header, style='Surface.TFrame')
        self.view = ttk.Combobox(self.home_nav, values=VIEWS, state='readonly', width=23, style='Query.TCombobox')
        self.view.current(0)
        self.view.bind('<<ComboboxSelected>>', lambda event: self._switch_view(self.view.get()))
        self.controls.append(self.view)
        self.tabs = {}
        for name, title in TABS.items():
            button = ttk.Button(self.home_nav, text=title, style='Nav.TButton',
                                command=lambda v=name: self._switch_view(v))
            self.tabs[name] = button
            self.controls.append(button)
        header.bind('<Configure>', self._layout_header)

    def _layout_header(self, event=None):
        if self.service is None: return
        self.home_nav.pack(side='left', padx=(18, 0))
        # Keep the same navigation in narrow windows and for older, larger view sets.
        available = self.header.winfo_width()-sum(w.winfo_reqwidth() for w in self.header.pack_slaves()
                                                   if w != self.home_nav)-72
        tabbed = set(self.view['values']) == set(TABS) and sum(w.winfo_reqwidth() for w in self.tabs.values()) <= available
        if tabbed:
            self.view.pack_forget()
            for button in self.tabs.values(): button.pack(side='left')
        else:
            for button in self.tabs.values(): button.pack_forget()
            self.view.pack(side='left')

    def _switch_view(self, name):
        if self.busy or self.service is None: return
        if self.focused: self.toggle_focus()
        self.view.set(name)
        self._dependent_filters()
        self.update_view()

    def _build_paths_dialog(self):
        # These paths only matter when opening an older experiment by hand.
        self.path_dialog = tk.Toplevel(self.root)
        self.path_dialog.withdraw()
        self.path_dialog.title('Open saved run')
        self.path_dialog.protocol('WM_DELETE_WINDOW', lambda: self._show_paths(False))
        self.path_dialog.bind('<Escape>', lambda event: self._show_paths(False))
        self.paths_panel = paths = ttk.Frame(self.path_dialog, padding=18)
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
        self.load_button = ttk.Button(paths, text='Open run', style='Query.Primary.TButton', command=self.load)
        self.load_button.grid(row=4, column=1, sticky='e', pady=(12, 0))
        self.controls.append(self.load_button)
        ttk.Button(paths, text='Cancel', command=lambda: self._show_paths(False)).grid(row=4, column=2, pady=(12, 0))

    def _build(self):
        self.root.configure(background='#f3f5f9')
        self._build_header()
        self._build_paths_dialog()
        self.view_controls = filters = ttk.Frame(self.root, padding=(16, 10, 16, 0))
        self.filter_vars = {}
        for name, label, width in [('condition', 'Test input', 22), ('capacity', 'Per class', 6),
                                   ('beta', 'Beta', 6), ('steps', 'Reads', 4),
                                   ('seed', 'Seed', 4), ('digit', 'Class', 15)]:
            box = ttk.Frame(filters)
            ttk.Label(box, text=label, style='Muted.TLabel').pack(side='left', padx=(0, 6))
            variable = tk.StringVar()
            combo = ttk.Combobox(box, textvariable=variable, state='readonly', width=width, style='Query.TCombobox')
            combo.pack(side='left')
            combo.bind('<<ComboboxSelected>>', self._filter_changed)
            self.filter_vars[name] = variable
            setattr(self, name, combo)
            self.controls.append(combo)
        self._build_recall_filters(filters)
        self.zoom = tk.BooleanVar(value=False)
        self.zoom_button = ttk.Checkbutton(filters, text='Zoom accuracy axis', variable=self.zoom, command=self.update_view)
        self.advanced_button = ttk.Button(filters, text='Filters', command=self.toggle_advanced)
        self.update_button = ttk.Button(filters, text='Update view', style='Query.Primary.TButton', command=self.update_view)
        self.navigation = ttk.Frame(filters)
        self.example_prev, self.example_next = self._arrows(self.navigation)
        self.controls.extend([self.zoom_button, self.advanced_button, self.update_button])
        self.pane = pane = ttk.Panedwindow(self.root, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=14, pady=12)
        self._build_query_controls()
        self.sidebar = sidebar = ttk.Frame(pane)
        filter_frame, _, filters = self._scrollable(sidebar)
        filter_frame.pack(fill='both', expand=True)
        ttk.Label(filters, text='Advanced filters', font=('Segoe UI', 11, 'bold')).pack(anchor='w', pady=(4, 8))
        self.outcome_group, self.axis_group = ttk.Frame(filters), ttk.Frame(filters)
        self.outcome = self._combo(self.outcome_group, 'Example outcome', ['all', 'helped', 'harmed', 'wrong', 'both wrong'])
        self.method = self._combo(self.outcome_group, 'Outcome filter method', [NAMES[m] for m in METHODS])
        self.axis = self._combo(self.axis_group, 'Sensitivity axis', ['Memory capacity', 'Beta', 'Retrieval steps'])
        ttk.Button(filters, text='Apply filters', command=self.update_view).pack(anchor='w', pady=(12, 4), side='bottom')
        chart_tab = ttk.Frame(pane, style='Surface.TFrame'); pane.add(chart_tab, weight=1)
        self.method_tabs = ttk.Notebook(chart_tab)
        for method in METHODS:
            self.method_tabs.add(ttk.Frame(self.method_tabs, height=1), text=NAMES[method])
        self.method_tabs.bind('<<NotebookTabChanged>>', self._method_changed)
        self.method_tabs.bind('<Button-1>', lambda e: 'break' if self.busy else None)
        self.method_tabs.bind('<KeyPress>', lambda e: 'break' if self.busy else None)
        self.caption = tk.StringVar(value='Load an experiment from Menu or import a model ZIP to start.')
        self.caption_label = ttk.Label(chart_tab, textvariable=self.caption, style='Caption.TLabel',
                                       wraplength=1000, padding=(14, 10))
        self.caption_label.pack(fill='x')
        self.caption_label.bind('<Configure>', lambda e: self.caption_label.configure(wraplength=max(200, e.width-32)))
        self.chart_container, self.chart_scroll, self.plot_frame = self._scrollable(chart_tab)
        self.chart_scroll.configure(background='white')
        self.plot_frame.configure(style='Surface.TFrame')
        self.chart_container.pack(fill='both', expand=True)
        self.live_results_header = ttk.Frame(chart_tab, style='Surface.TFrame', padding=(16, 12, 16, 8))
        self.result_mode = ttk.Combobox(self.live_results_header, state='readonly', width=20, style='Query.TCombobox',
            values=['Top memories', 'Attention weights', 'Nearest images'])
        self.result_mode.current(0)
        self.result_mode.pack(side='right')
        self.result_mode.bind('<<ComboboxSelected>>', self._live_mode_changed)
        self.controls.append(self.result_mode)
        self.results_title = tk.StringVar(value='Memory predictions')
        ttk.Label(self.live_results_header, textvariable=self.results_title, style='Section.TLabel').pack(side='left')
        self.live_plot_frame = ttk.Frame(chart_tab, style='Surface.TFrame')
        self.live_hint = tk.StringVar()
        self.live_note = ttk.Label(chart_tab, style='CardMuted.TLabel', textvariable=self.live_hint, padding=(16, 7))
        self.live_note.bind('<Configure>', lambda e: self.live_note.configure(wraplength=max(200, e.width-36)))
        self.status = tk.StringVar()
        self.progress = ttk.Progressbar(self.root, mode='indeterminate', length=160)
        self.root.bind('<MouseWheel>', self._wheel, add=True)
        self._navigation_state()

    def _build_recall_filters(self, parent):
        self.recall_panel = ttk.Frame(parent)
        self.recall_fields = {}
        for name, label, width in [('bank', 'Stored memories', 17), ('noise', 'Embedding noise', 12),
                                   ('size', 'Vectors per bank', 13), ('beta', 'Beta', 8), ('scope', 'Results', 16)]:
            group = ttk.Frame(self.recall_panel)
            group.pack(side='left', padx=(0, 18))
            ttk.Label(group, text=label, style='Muted.TLabel').pack(anchor='w', pady=(0, 3))
            combo = ttk.Combobox(group, state='readonly', width=width, style='Query.TCombobox')
            combo.pack(anchor='w')
            combo.bind('<<ComboboxSelected>>', self._recall_changed)
            self.recall_fields[name] = combo
            self.controls.append(combo)

    def _choose_recall_folder(self):
        if self.busy: return
        if getattr(self.service, 'multilayer', False):
            from tkinter import messagebox
            messagebox.showinfo('Recall', 'This model includes recall for each layer. Choose a layer in Recall. '
                                'To open the earlier original-vector sweep, first select its single-layer model.',
                                parent=self.root)
            self._switch_view('Recall')
            return
        if not hasattr(self.service, 'bundle'):
            from tkinter import messagebox
            messagebox.showinfo('Recall', 'Select a trained model first, or import a model ZIP from Menu.', parent=self.root)
            return
        folder = filedialog.askdirectory(parent=self.root, title='Select the results folder containing mnist or fashion-mnist')
        if folder:
            self.recall_folder = Path(folder)
            self.recall_report = None
            self._switch_view('Recall')

    def _open_recall(self):
        from dashboard.recall import load_recall
        self.applied = dict(view='Recall')
        if getattr(self.service, 'multilayer', False):
            layer = PLACEMENTS[self.layer.get()]
            self._recall_loaded(self.service.recall(layer))
            return
        if self.recall_report is not None:
            self._recall_changed()
            return
        self._clear_view()
        self.caption.set('Checking saved recall results for this model…')
        bundle, folder = self.service.bundle, self.recall_folder
        self._submit(lambda: load_recall(bundle, ROOT, folder), self._recall_loaded)

    def _recall_loaded(self, report):
        self.recall_report = report
        fields = self.recall_fields
        options = [] if report.conditions(False).empty else ['Original vectors']
        if not report.conditions(True).empty: options.append('Prototype banks')
        self._choose(fields['bank'], options)
        scopes = [f'Seed {report.seed}']
        if len(report.seeds) > 1: scopes.insert(0, f'Mean of {len(report.seeds)} seeds')
        self._choose(fields['scope'], scopes, scopes[-1] if fields['scope'].get().startswith('Seed ') else scopes[0])
        self._recall_changed()

    def _recall_changed(self, event=None):
        if self.busy or self.recall_report is None: return
        fields, report = self.recall_fields, self.recall_report
        prototypes = fields['bank'].get() == 'Prototype banks'
        rows = report.conditions(prototypes)
        noise_choices = {'Exact' if n == 0 else str(n): n for n in sorted(rows.noise.unique())}
        self._choose(fields['noise'], noise_choices)
        noise = noise_choices[fields['noise'].get()]
        rows = rows[rows.noise.eq(noise)]
        sizes = {f'{int(n):,}': int(n) for n in sorted(rows.n.unique(), reverse=True)}
        self._choose(fields['size'], sizes)
        size = sizes[fields['size'].get()]
        betas = [f'{b:g}' for b in sorted(rows[rows.n.eq(size)].beta.unique(), reverse=True)]
        self._choose(fields['beta'], betas)
        summary = report.summary(prototypes=prototypes, noise=noise, size=size,
                                 beta=float(fields['beta'].get()), average=fields['scope'].current() == 0)
        caption = ('Each method queries its own prototypes. These banks contain different targets.'
                   if prototypes else 'Each read uses the previous result as its next query. Noise is applied to the starting vector.')
        self._display(ViewResult(lambda: charts.recall(summary), summary, caption))
        for combo in fields.values():
            combo.configure(state='readonly' if len(combo['values']) > 1 else 'disabled')

    def _wheel(self, event):
        widget = event.widget
        while isinstance(widget, tk.Misc):
            if widget in (self.input_scroll, self.chart_scroll):
                widget.yview_scroll(-1 if event.delta > 0 else 1, 'units')
                return
            widget = widget.master

    def _arrows(self, parent):
        buttons = []
        for title, offset in [('←', -1), ('→', 1)]:
            button = ttk.Button(parent, text=title, style='Query.Secondary.TButton',
                                command=lambda step=offset: self.navigate(step))
            button.pack(side='left', padx=(4, 0))
            self.controls.append(button)
            buttons.append(button)
        return buttons

    def _build_query_controls(self):
        self.query_panel = ttk.Frame(self.pane, width=460)
        self.live_action_bar = ttk.Frame(self.query_panel, padding=(0, 8, 6, 0))
        self.live_action_bar.pack(side='bottom', fill='x')
        self.live_query_button = ttk.Button(self.live_action_bar, text='Run query →',
            style='Query.Primary.TButton', command=self.update_view)
        self.live_query_button.pack(side='left')
        self.controls.append(self.live_query_button)
        self.live_read_summary = tk.StringVar()
        ttk.Label(self.live_action_bar, textvariable=self.live_read_summary, style='Muted.TLabel').pack(side='left', padx=12)
        container, self.input_scroll, panel = self._scrollable(self.query_panel, width=440)
        container.pack(fill='both', expand=True)
        panel.configure(padding=(0, 0, 7, 0))

        def card():
            shell = ttk.Frame(panel, style='Card.TFrame', padding=(16, 12))
            shell.pack(fill='x', pady=(0, 9))
            return shell

        def field(parent, title, variable, width=8, values=None):
            group = ttk.Frame(parent, style='Surface.TFrame')
            group.pack(side='left', anchor='n', padx=(0, 12))
            label = ttk.Label(group, text=title, style='CardMuted.TLabel')
            label.pack(anchor='w', pady=(0, 3))
            if values is not None:
                widget = ttk.Combobox(group, textvariable=variable, values=values, state='readonly',
                                      width=width, style='Query.TCombobox')
            else:
                widget = ttk.Entry(group, textvariable=variable, width=width, style='Query.TEntry')
                widget.bind('<Return>', lambda event: self.update_view())
            widget.pack(anchor='w')
            self.controls.append(widget)
            return widget, label

        image_card = card()
        heading = ttk.Frame(image_card, style='Surface.TFrame')
        heading.pack(fill='x', pady=(0, 9))
        ttk.Label(heading, text='Input image', style='Section.TLabel').pack(side='left')
        self.image_button = ttk.Button(heading, text='Open image…', command=self.open_query_image, style='Action.TButton')
        self.image_button.pack(side='right')
        self.controls.append(self.image_button)
        self.live_test_fields = ttk.Frame(image_card, style='Surface.TFrame')
        self.live_index = tk.StringVar(value='0')
        self.live_class_combo, _ = field(self.live_test_fields, 'Class', self.filter_vars['digit'], 12, ['All'])
        self.live_class_combo.bind('<<ComboboxSelected>>', self._class_changed)
        self.live_sample_entry, _ = field(self.live_test_fields, 'Sample #', self.live_index, 6)
        arrows = ttk.Frame(self.live_test_fields, style='Surface.TFrame')
        arrows.pack(side='left', anchor='s')
        self.previous_button, self.next_button = self._arrows(arrows)
        self.live_upload_fields = ttk.Frame(image_card, style='Surface.TFrame')
        self.live_label = tk.StringVar(value='Unknown')
        self.live_label_combo, _ = field(self.live_upload_fields, 'True class (optional)', self.live_label, 15, ['Unknown'])
        self.test_button = ttk.Button(self.live_upload_fields, text='Use test images', command=self.use_test_query,
                                      style='Query.Secondary.TButton')
        self.test_button.pack(side='left', anchor='s')
        self.controls.append(self.test_button)
        self.previews = images = ttk.Frame(image_card, style='Surface.TFrame')
        images.pack(fill='x', pady=(12, 0))
        self.query_image_labels = []
        self.live_source_text = tk.StringVar(value='Original')
        self.live_input_text = tk.StringVar(value='Model input')
        for title in (self.live_source_text, self.live_input_text):
            group = ttk.Frame(images, style='Surface.TFrame')
            group.pack(side='left', expand=True)
            label = ttk.Label(group, style='Card.TLabel', anchor='center')
            label.pack()
            self.query_image_labels.append(label)
            ttk.Label(group, textvariable=title, style='CardMuted.TLabel').pack(pady=(5, 0))
        self.live_input_info = tk.StringVar()
        ttk.Label(image_card, textvariable=self.live_input_info, anchor='center',
                  style='Card.TLabel', font=('Segoe UI', 10, 'bold')).pack(fill='x', pady=(9, 0))

        noise_card = card()
        ttk.Label(noise_card, text='Image noise', style='Section.TLabel').pack(anchor='w', pady=(0, 8))
        noise_fields = ttk.Frame(noise_card, style='Surface.TFrame')
        noise_fields.pack(fill='x')
        self.live_noise = tk.StringVar(value='None')
        self.live_noise_combo = ttk.Combobox(noise_fields, textvariable=self.live_noise,
            values=['None', 'Gaussian', 'Salt & pepper', 'Occlusion'], state='readonly', width=14, style='Query.TCombobox')
        self.live_noise_combo.pack(side='left')
        self.controls.append(self.live_noise_combo)
        self.live_level = tk.StringVar(value='0')
        self.live_level_entry = ttk.Entry(noise_fields, textvariable=self.live_level, width=5, style='Query.TEntry')
        self.live_level_entry.bind('<Return>', lambda event: self.update_view())
        self._slider_syncing = False
        self.live_amount_slider = ttk.Scale(noise_fields, from_=0, to=1, length=90,
            orient='horizontal', style='Query.Horizontal.TScale', command=self._slider_changed)
        self.controls.extend([self.live_level_entry, self.live_amount_slider])
        self.live_noise_hint = tk.StringVar()
        ttk.Label(noise_card, textvariable=self.live_noise_hint, style='CardMuted.TLabel').pack(anchor='w', pady=(6, 0))
        self._query_traces = [(self.live_level, self.live_level.trace_add('write', self._noise_entry_changed))]
        self.live_options_visible = False
        self.live_options_button = ttk.Button(panel, text='Retrieval settings ▸', style='Query.Link.TButton',
                                              command=self.toggle_query_options)
        self.live_options_button.pack(anchor='w')
        self.live_options = ttk.Frame(panel, style='Card.TFrame', padding=12)
        model = ttk.Frame(self.live_options, style='Surface.TFrame')
        model.pack(anchor='w')
        self.live_model_combos = {}
        for name, title in [('beta', 'Beta'), ('steps', 'Reads'), ('capacity', 'Per class'), ('seed', 'Seed')]:
            combo, _ = field(model, title, self.filter_vars[name], 6, [])
            combo.bind('<<ComboboxSelected>>', self._dependent_filters)
            self.live_model_combos[name] = combo
            variable = self.filter_vars[name]
            self._query_traces.append((variable, variable.trace_add('write', self._read_summary_changed)))
        extra = ttk.Frame(self.live_options, style='Surface.TFrame')
        extra.pack(anchor='w', pady=(10, 0))
        self.live_noise_seed = tk.StringVar(value='1729')
        field(extra, 'Noise seed', self.live_noise_seed, 10)
        self.live_invert = tk.BooleanVar(value=False)
        invert = ttk.Checkbutton(extra, text='Invert pixels', variable=self.live_invert, style='Query.TCheckbutton')
        invert.pack(side='left', anchor='s', pady=5)
        self.controls.append(invert)
        self.live_noise_combo.bind('<<ComboboxSelected>>', self._noise_changed)
        self._noise_changed()
        for variable in (self.live_index, self.live_label, self.live_level, self.live_noise_seed, self.live_invert):
            self._query_traces.append((variable, variable.trace_add('write', self._schedule_preview)))

    def toggle_query_options(self):
        self.live_options_visible = not self.live_options_visible
        if self.live_options_visible:
            self.live_options.pack(fill='x', pady=(0, 9))
        else:
            self.live_options.pack_forget()
        self.live_options_button.configure(text='Retrieval settings ▾' if self.live_options_visible else 'Retrieval settings ▸')
        self.root.update_idletasks()
        self.input_scroll.yview_moveto(1 if self.live_options_visible else 0)

    def _read_summary_changed(self, *args):
        k, beta, steps = (self.filter_vars[name].get() for name in ('capacity', 'beta', 'steps'))
        reads = '1 read' if steps == '1' else f'{steps} reads'
        self.live_read_summary.set(f'{k} per class   ·   β {beta}   ·   {reads}' if k and beta and steps else '')

    def _class_changed(self, event=None):
        self.live_index.set('0')
        self.update_view()

    def _cancel_preview(self):
        if self.preview_id is not None:
            self.root.after_cancel(self.preview_id)
            self.preview_id = None

    def _schedule_preview(self, *args):
        if self._syncing or self.busy or self.service is None or self.view.get() != 'Live query': return
        self._cancel_preview()
        self.preview_id = self.root.after(150, self._preview_input)

    def _preview_input(self):
        self.preview_id = None
        if not self.busy and self.view.get() == 'Live query':
            self.update_view(preview_only=True)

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
        active, hidden = (self.live_test_fields, self.live_upload_fields) if self.live_image is None else (
            self.live_upload_fields, self.live_test_fields)
        hidden.pack_forget()
        active.pack(fill='x', before=self.previews)
        if self.live_noise.get() == 'None':
            self.live_level_entry.pack_forget()
            self.live_amount_slider.pack_forget()
        else:
            self.live_level_entry.pack(side='right')
            self.live_amount_slider.pack(side='left', expand=True, fill='x', padx=12)

    def _noise_changed(self, event=None):
        kind = self.live_noise.get()
        amount, hint = {
            'Gaussian': ('0.1', 'Standard deviation on a pixel scale of 0 to 1.'),
            'Salt & pepper': ('0.15', 'Fraction of pixels replaced with black or white.'),
            'Occlusion': ('10', 'Side length of the black square in pixels.'),
            'None': ('0', 'Choose a noise type to change the model input.'),
        }[kind]
        self.live_amount_slider.configure(to=28 if kind == 'Occlusion' else 1)
        self.live_level.set(amount)
        self.live_noise_hint.set(hint)
        self._sync_query_field_states()

    def _filter_changed(self, event):
        self._dependent_filters(event)
        if hasattr(self.service, 'bundle'):
            self.update_view()

    def _sync_filters(self):
        view = self.view.get()
        for widget in self.view_controls.pack_slaves(): widget.pack_forget()
        self.view_controls.pack_forget()
        if self.focused or view in ('Live query', 'Training', 'Computational cost') or self.service is None:
            return
        self.view_controls.pack(fill='x', before=self.pane)
        if view == 'Recall':
            if self.recall_report is not None: self.recall_panel.pack(side='left')
            return
        if view in EXAMPLE_VIEWS:
            self.navigation.pack(side='right')
        if not hasattr(self.service, 'bundle'):
            self.update_button.pack(side='right', padx=6)
        if view in (*EXAMPLE_VIEWS, 'Sensitivity'):
            self.advanced_button.pack(side='right', padx=3)
        if view in ('Overview', 'Sensitivity') and not (
                getattr(self.service, 'multilayer', False) and self.layer.get() == 'All layers'):
            self.zoom_button.pack(side='right', padx=6)
        fields = [self.condition, self.capacity, self.beta, self.steps]
        if view in ('Stored memories', 'Memory geometry'):
            fields = [self.capacity]
        if view not in ('Overview', 'Sensitivity'): fields.append(self.seed)
        if view in (*EXAMPLE_VIEWS, 'Stored memories', 'Memory geometry'): fields.append(self.digit)
        for combo in fields:
            if len(combo['values']) > 1 or combo == self.condition:
                combo.master.pack(side='left', padx=(0, 12))

    def _sync_query_panel(self):
        view = self.view.get()
        live = view == 'Live query'
        for name, button in self.tabs.items():
            button.configure(style='Selected.Nav.TButton' if view == name else 'Nav.TButton')
        self._sync_filters()
        self._sync_sidebar()
        if live and not self.focused:
            if str(self.query_panel) not in self.pane.panes():
                self.pane.insert(0, self.query_panel, weight=2)
                self.root.update_idletasks()
                width = max(800, self.pane.winfo_width())
                self.pane.sashpos(0, self._query_sash or max(380, round(width*.41)))
        elif str(self.query_panel) in self.pane.panes():
            self._query_sash = self.pane.sashpos(0)
            self.pane.forget(self.query_panel)
        if live:
            self.chart_container.pack_forget()
            self.method_tabs.pack_forget()
            self.caption_label.pack_forget()
            self.live_results_header.pack(fill='x')
            self.live_note.pack(side='bottom', fill='x')
            self.live_plot_frame.pack(fill='both', expand=True)
        else:
            self.live_results_header.pack_forget()
            self.live_note.pack_forget()
            self.live_plot_frame.pack_forget()
            self.chart_container.pack(fill='both', expand=True)
            if self.focused: self.caption_label.pack_forget()
            else: self.caption_label.pack(fill='x', before=self.chart_container)
        self.update_button.configure(text='Query all banks' if live else 'Update view')

    def _show_query_preview(self, preview, result):
        from PIL import Image, ImageTk
        size = 112 if self.root.winfo_height() >= 640 else 92
        self._query_photos = []
        for label, key in zip(self.query_image_labels, ('clean', 'noisy')):
            pixels = (preview[key].squeeze().clip(0, 1)*255).round().astype('uint8')
            photo = ImageTk.PhotoImage(Image.fromarray(pixels).resize((size, size), Image.Resampling.NEAREST), master=self.root)
            label.configure(image=photo, text=''); self._query_photos.append(photo)
        truth = 'Unknown' if preview['label'] is None else preview.get('label_name',str(preview['label']))
        self.live_source_text.set('Original' if preview['label'] is None else f'Original  ·  {truth}')
        self.live_input_text.set('Model input' if preview['kind'] == 'clean' else 'Noisy input')
        if result is None:
            self.live_input_info.set('Preview only')
            self.results_title.set('Memory predictions')
            self.live_hint.set('')
            self.result_mode.configure(state='disabled')
            return
        direct = result['direct']
        verdict = 'Unlabeled' if direct['correct'] is None else 'Correct' if direct['correct'] else 'Wrong'
        self.live_input_info.set(f'Direct CNN  ·  {direct["prediction_name"]}  ·  {verdict}  ·  {direct["confidence"]:.1%} confidence')
        outputs = [row for group in result.get('layers', {'one': result}).values()
                   for row in group['methods'].values()]
        correct = sum(row['correct'] is True for row in outputs)
        self.results_title.set('Memory predictions' if preview['label'] is None else f'{correct} of {len(outputs)} correct')
        self.live_hint.set({
            'Top memories': 'Each image shows the most attended memory. K-means uses a nearby training image for its center.',
            'Attention weights': 'Each bar shows the weight of one memory. The highlighted bar has the largest weight.',
            'Nearest images': 'Each image is the closest training example to the returned vector. These are previews, not reconstructions.',
            'Feature maps': 'Retrieved activations. L1 and L5 show channel means. L8 shows all 64 features in an 8 × 8 grid.',
        }[self.result_mode.get()])
        if 'layers' in result:
            measure = 'top attention' if self.result_mode.current() == 1 else 'classifier confidence'
            self.live_hint.set(f'Cells show prediction, verdict and {measure}. ' + self.live_hint.get())
        self.result_mode.configure(state='readonly')

    def _live_mode_changed(self, event=None):
        if self.busy or not self.applied or self.applied['view'] != 'Live query' or self.current_result is None: return
        old = self.current_result
        self._display(ViewResult(caption=old.caption, index=old.index, count=old.count, detail=old.detail))

    def open_query_image(self):
        path = filedialog.askopenfilename(parent=self.root, title='Choose an image',
            filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('All files', '*.*')])
        if not path: return
        try: image = load_image(path)
        except Exception as error:
            self._show_error(error); return
        self.live_image = image; self.live_source_name = Path(path).name
        self.live_label.set('Unknown'); self.live_index.set('0'); self.live_invert.set(False)
        self.update_view(preview_only=True)

    def use_test_query(self):
        self.live_image = None; self.live_index.set('0'); self.live_invert.set(False)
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
        self.dataset_group.pack(side='right')
        self._layout_header()

    def _dataset_changed(self, event=None):
        if self.busy: return
        path = self.dataset_lookup.get(self.dataset_choice.get())
        if path is None: return
        self._bundle_imported(path)

    def import_query_bundle(self):
        if self.busy: return
        path = filedialog.askopenfilename(parent=self.root, title='Import a server-trained model bundle', filetypes=[('Query bundle ZIP','*.zip')])
        if not path: return
        from hopfieldpc.bundles import import_bundle
        self._submit(lambda:import_bundle(path, ROOT/'bundles'), self._bundle_imported)

    def _bundle_imported(self, path):
        self._previous_view = self.view.get() if hasattr(self.service, 'bundle') else None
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
            self.paths_panel.pack(fill='both', expand=True)
            self.path_dialog.transient(self.root)
            self.path_dialog.geometry(f'680x230+{self.root.winfo_rootx()+60}+{self.root.winfo_rooty()+60}')
            self.path_dialog.deiconify()
            self.path_dialog.lift()
        else:
            self.path_dialog.withdraw()
            self.paths_panel.pack_forget()

    def toggle_advanced(self):
        if self.focused: self.toggle_focus()
        self.advanced_visible = not self.advanced_visible
        self._sync_sidebar()

    def _sync_sidebar(self):
        visible = self.advanced_visible and not self.focused and self.view.get() in (*EXAMPLE_VIEWS, 'Sensitivity')
        if visible:
            self.outcome_group.pack_forget()
            self.axis_group.pack_forget()
            group = self.axis_group if self.view.get() == 'Sensitivity' else self.outcome_group
            group.pack(fill='x')
            if str(self.sidebar) not in self.pane.panes():
                self.pane.insert(0, self.sidebar, weight=0)
                self.pane.sashpos(0, self.sidebar_width)
        elif str(self.sidebar) in self.pane.panes():
            self.sidebar_width = self.pane.sashpos(0)
            self.pane.forget(self.sidebar)
        self.advanced_button.configure(text='Hide filters' if visible else 'Filters')

    def toggle_focus(self):
        self.focused = not self.focused
        self.focus_mode.set(self.focused)
        self._show_paths(False)
        self._sync_query_panel()

    def _sync_toolbar(self):
        if self.toolbar is None: return
        if self.show_tools.get():
            self.toolbar.pack(fill='x', before=self.canvas.get_tk_widget())
        else:
            if self.toolbar.mode.name == 'PAN': self.toolbar.pan()
            if self.toolbar.mode.name == 'ZOOM': self.toolbar.zoom()
            self.toolbar.pack_forget()

    def _save_plot(self):
        if self.toolbar is not None: self.toolbar.save_figure()

    def _combo(self, parent, label, options):
        ttk.Label(parent, text=label).pack(anchor='w', pady=(8, 2))
        combo = ttk.Combobox(parent, values=options, state='readonly', width=28); combo.pack(fill='x')
        if options: combo.current(0)
        self.controls.append(combo)
        return combo

    def browse(self, variable):
        path = filedialog.askdirectory(parent=self.path_dialog, title='Choose saved artifact directory')
        if path: variable.set(path)

    def _set_busy(self, busy):
        self.busy = busy
        for widget in self.controls: widget.configure(state='disabled' if busy else 'readonly' if isinstance(widget, ttk.Combobox) else 'normal')
        self._sync_query_field_states()
        if busy:
            self.progress.place(x=0, y=self.header.winfo_height(), relwidth=1, height=3)
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.place_forget()
            self._navigation_state()

    def _submit(self, work, callback):
        if self.busy or self.closed: return
        self._cancel_preview()
        self._set_busy(True)
        self.status.set('Working…')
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
                self._show_error(error)
            else:
                try: callback(result)
                except Exception as error: self._show_error(error)
        self.poll_id = self.root.after(80, self._poll)

    def _show_error(self, error):
        self._clear_view()
        self.caption.set(f'Unavailable: {error}' if isinstance(error, (Unavailable, FileNotFoundError)) else str(error))
        self.status.set('View unavailable')
        if self.service is None:
            self.home_nav.pack_forget()
            self.view_controls.pack_forget()
            self.method_tabs.pack_forget()
            self.dataset_choice.set('')
            for panel in (self.query_panel, self.sidebar):
                if str(panel) in self.pane.panes(): self.pane.forget(panel)
            self.live_results_header.pack_forget()
            self.live_plot_frame.pack_forget()
            self.live_note.pack_forget()
            self.chart_container.pack(fill='both', expand=True)
            self.caption_label.pack(fill='x', before=self.chart_container)
            ttk.Button(self.plot_frame, text='Import model ZIP…', style='Query.Primary.TButton',
                       command=self.import_query_bundle).pack(pady=24)
        elif self.view.get() == 'Recall':
            self.caption_label.pack(fill='x', before=self.chart_container)
            ttk.Button(self.plot_frame, text='Choose results folder…', style='Query.Primary.TButton',
                       command=self._choose_recall_folder).pack(pady=24)
        elif self.view.get() == 'Live query':
            self.live_input_info.set('Check the input')
            self.results_title.set('Memory predictions')
            self.live_hint.set('')
            self.result_mode.configure(state='disabled')
            ttk.Label(self.live_plot_frame, textvariable=self.caption, style='Caption.TLabel',
                      wraplength=380, anchor='center').pack(fill='both', expand=True)
        else:
            self.caption_label.pack(fill='x', before=self.chart_container)

    def load(self):
        if self.busy: return
        source, data, comparison, smoke = self.source.get(), self.data.get(), self.comparison.get(), self.allow_smoke.get()
        self._show_paths(False)
        self.service = self.applied = None
        self._clear_view()
        self.caption.set('Opening saved run…')
        self._submit(lambda: self.loader(source, data, comparison or None, allow_smoke=smoke), self._loaded)

    def auto_load(self):
        from dashboard.discovery import find_and_load
        self.auto_id = None
        if self.busy or self.closed: return
        self.service = self.applied = None
        self._clear_view()
        self.caption.set('Opening your model…')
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
        self.layer.set('All layers')
        self.result_mode['values'] = ['Top memories', 'Attention weights',
                                      'Feature maps' if getattr(service, 'multilayer', False) else 'Nearest images']
        self.result_mode.current(0)
        names = getattr(service, 'class_names', [str(i) for i in range(10)])
        choices = [str(i) if str(i)==name else f'{i} · {name}' for i,name in enumerate(names)]
        self._choose(self.digit, ['All', *choices], 'All')
        self.live_class_combo['values'] = ['All', *choices]
        self.live_label_combo['values'] = ['Unknown', *choices]
        self.live_class_combo.configure(width=14 if any(name!=str(i) for i,name in enumerate(names)) else 10)
        self.recall_report = None
        allowed = list(TABS) if hasattr(service, 'bundle') else VIEWS
        preferred = getattr(self, '_previous_view', None) or 'Live query'
        self._previous_view = None
        self._choose(self.view, allowed, preferred if hasattr(service, 'bundle') else 'Stored memories')
        self._refresh_dataset_catalog()
        warning = ' — SMOKE TEST' if cfg['profile'].startswith('smoke') else ''
        self.root.title('Hopfield Research Explorer' + warning)
        labels = {value: name for name, value in NOISE_NAMES.items()}
        self.condition_lookup = {}
        for kind, level in sorted({(s.kind, s.level) for s in service.settings}):
            name = 'Clean images' if kind == 'clean' else f'{labels.get(kind,kind)} {level:g}'
            self.condition_lookup[name] = (kind, level)
        self._choose(self.condition, self.condition_lookup); self._choose(self.seed, cfg['seeds'])
        self._show_paths(False)
        self._dependent_filters()
        self.update_view()

    def _layer_changed(self, event=None):
        if self.busy or not getattr(self.service, 'multilayer', False):
            return
        self.recall_report = None
        self.update_view()

    def _dependent_filters(self, event=None):
        if self.service is None: return
        if getattr(self.service, 'multilayer', False) and self.view.get() != 'Training':
            options = list(PLACEMENTS)
            if self.view.get() in ('Stored memories', 'Recall'):
                options = options[1:]
            self._choose(self.layer, options)
            self.layer_box.pack(side='right')
        else:
            self.layer_box.pack_forget()
        self._layout_header()
        if self.view.get() != 'Recall': self._set_filter_values(event)
        self._sync_query_panel()
        if event is not None and self.view.get() == 'Live query': self._schedule_preview()

    def _set_filter_values(self, event):
        if self.view.get() == 'Live query':
            self._choose(self.condition, ['Live image noise'])
            capacity = self.capacity.get()
            self._choose(self.capacity, self.service.capacities,
                         self.service.cfg['main_capacity'] if capacity not in list(map(str, self.service.capacities)) else None)
            beta = self.beta.get()
            betas = sorted(set([.5, 2., 5., 10., 20., 50., 100., 200., *map(float, self.service.cfg['betas'])]))
            self._choose(self.beta, betas, float(self.service.cfg['main_beta']) if beta not in list(map(str, betas)) else None)
            self._choose(self.steps, [1, 2, 3])
            for name, combo in self.live_model_combos.items():
                combo['values'] = getattr(self, name)['values']
                if len(combo['values']) > 1: combo.master.pack(side='left', anchor='n', padx=(0, 12))
                else: combo.master.pack_forget()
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
            layer=PLACEMENTS[self.layer.get()] if getattr(self.service, 'multilayer', False) else 'L8',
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
        self._cancel_preview()
        try:
            if self.view.get() == 'Recall':
                self._open_recall()
                return
            selection = self._selection()
            if selection['view'] == 'Live query': selection['query']['preview_only'] = preview_only
            self.applied = selection
            if preview_only:
                # Only a 28 × 28 preview. Keep typing and slider dragging uninterrupted.
                self._display(prepare_view(**selection))
            else:
                self._submit(lambda: prepare_view(**selection), self._display)
        except Exception as error:
            self._show_error(error)

    def navigate(self, offset):
        if self.busy or self.applied is None or self.current_result is None: return
        index = self.current_result.index + offset
        if self.applied['view'] == 'Live query':
            self.live_index.set(str(index))
            self.update_view()
            return
        selection = self.applied.copy()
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
            third = 'Feature maps' if getattr(self.service, 'multilayer', False) else 'Output previews'
            mode = ('Retrieved memories', 'Attention', third)[self.result_mode.current()]
            result.figure = (lambda: charts.live_query(data, mode)) if data is not None else None
            if data is None:
                ttk.Label(self.live_plot_frame, text='Select Run query to compare all four methods.',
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
            self.toolbar = NavigationToolbar2Tk(self.canvas, target, pack_toolbar=False)
            self.canvas.get_tk_widget().pack(fill='both' if live else 'x', expand=True)
            self._sync_toolbar()
            self.canvas.draw()
            if hasattr(result.figure, 'memory_axes'):
                self.canvas.mpl_connect('button_press_event', self._memory_clicked)
        self.current_table = result.table
        if live and self.live_index.get() != str(result.index):
            self._syncing = True
            try: self.live_index.set(str(result.index))
            finally: self._syncing = False
        self.chart_scroll.yview_moveto(0)
        self.status.set('Ready')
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
        for prev, nxt in ((self.previous_button, self.next_button), (self.example_prev, self.example_next)):
            prev.configure(state='normal' if not self.busy and result and result.count and result.index>0 else 'disabled')
            nxt.configure(state='normal' if not self.busy and result and result.count and result.index<result.count-1 else 'disabled')

    def close(self):
        self._cancel_preview()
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
