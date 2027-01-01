from pathlib import Path
import hashlib
import shutil
import threading
import time
import tkinter as tk

import numpy as np
import pandas as pd
import pytest

from dashboard import charts
from dashboard.service import (ALL_METHODS, METHODS, DashboardService, Setting,
                               Unavailable, aggregate_accuracy)

ROOT = Path(__file__).resolve().parents[2]


def hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


def test_results_match_reader_and_source_is_unchanged(service):
    before = hashes(service.source)
    setting = Setting('gaussian', .1, 8, 20., 2)
    assert setting in service.settings
    expected = service.reader.predictions(0, 'gaussian', .1, 8, 20., 2)
    actual = service.predictions(0, setting)
    for method in ALL_METHODS:
        np.testing.assert_array_equal(expected[method], actual[method])
    matrices, paired = service.confusions(0, setting)
    for method in ALL_METHODS:
        assert matrices[method].sum() == len(actual['labels'])
        assert matrices[method].trace() == int((actual[method] == actual['labels']).sum())
    for row in paired.itertuples():
        assert row.delta_vs_direct == pytest.approx((row.helped-row.harmed)/len(actual['labels']))
    selected = service.examples(0, setting, digit=3)
    assert len(selected) == 10
    example = service.example(0, setting, digit=3)
    for method in METHODS:
        assert example['methods'][method]['class_attention'].sum() == pytest.approx(1., abs=1e-6)
    assert hashes(service.source) == before


def test_only_saved_compatible_settings_are_offered(service):
    assert Setting('gaussian', .999, 8, 20., 1) not in service.settings
    assert Setting('gaussian', .1, 4, 50., 2) not in service.settings
    assert all(type(s.level) is int for s in service.settings if s.kind == 'occlusion')
    with pytest.raises(Unavailable, match='no saved inputs'):
        service.predictions(0, Setting('gaussian', .999, 8, 20., 1))


def test_figures_and_sensitivity_do_not_pool_conditions(service):
    setting = Setting('gaussian', .1, 8, 20., 1)
    rows = service.metrics(setting)
    assert set(rows.kind) == {'clean', 'gaussian'}
    stats = aggregate_accuracy(rows)
    assert set(stats['count']) == {3}
    figure = charts.accuracy(rows)
    assert len(figure.axes[0].containers) == 5
    assert list(figure.axes[0].get_ylim()) == [0, 100]
    sensitivity = service.metrics(setting, 'steps')
    direct = sensitivity[sensitivity.method.eq('direct')]
    assert set(direct.steps) == {1, 2}
    assert (direct.groupby('seed').accuracy.nunique() == 1).all()
    assert (aggregate_accuracy(sensitivity, 'steps')['count'] == 3).all()
    matrices, _ = service.confusions(0, setting)
    assert sum(len(ax.images) for ax in charts.confusion(matrices).axes) == 5
    example = service.example(0, setting)
    assert len(charts.example(example).axes) == 19
    pca = service.geometry(0, 8, 0)
    assert sum(len(ax.collections) for ax in charts.geometry(pca).axes) == 8


def test_missing_history_and_cost_are_not_fabricated(service):
    with pytest.raises(Unavailable, match='history'):
        service.training()
    with pytest.raises(Unavailable, match='measurements'):
        service.costs()


def test_training_and_cost_charts_preserve_units():
    history = pd.DataFrame([dict(seed=0, epoch=1, direct_loss=.75, clean_val_accuracy=.82),
                            dict(seed=0, epoch=2, direct_loss=.5, clean_val_accuracy=.9)])
    figure = charts.training(history)
    assert list(figure.axes[0].lines[0].get_ydata()) == [.75, .5]
    assert list(figure.axes[1].lines[0].get_ydata()) == [82., 90.]
    costs = pd.DataFrame([dict(method=m, construction_seconds=2., incremental_peak_rss_bytes=2**20,
                               prototype_vector_bytes=2**10) for m in METHODS])
    figure = charts.costs(costs)
    assert figure.axes[0].patches[0].get_height() == 2.
    assert figure.axes[1].patches[0].get_height() == 1.
    assert figure.axes[2].patches[0].get_height() == 1.


def test_incompatible_or_corrupt_source_is_rejected(service, tmp_path):
    source = tmp_path/'bad'; shutil.copytree(service.source, source)
    path = source/'seed_0/model.pt'
    path.write_bytes(b'corrupted checkpoint')
    # Dataset is injected only for synthetic test artifacts; production uses MNIST.
    with pytest.raises(ValueError, match='checksum|Corrupted|fingerprint'):
        broken = DashboardService(source, '.', allow_smoke=True, data=service.reader.reader.data)
        broken.predictions(0, Setting('clean', 0., 8, 20., 1))


@pytest.fixture(scope='module')
def tk_session():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f'A graphical session is required: {error}')
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def desktop(tk_session):
    from dashboard.app import DashboardApp
    root = tk.Toplevel(tk_session)
    root.withdraw()
    app = DashboardApp(root)
    yield app
    if not app.closed: app.close()


def wait_for_desktop(app, seconds=40):
    until = time.monotonic()+seconds
    while app.busy and time.monotonic()<until:
        app.root.update()
        time.sleep(.01)
    app.root.update()
    assert not app.busy, app.status.get()


def test_desktop_landing_and_invalid_load(desktop):
    assert 'Load an experiment' in desktop.caption.get()
    desktop.load_button.invoke()
    assert desktop.busy
    wait_for_desktop(desktop)
    assert desktop.service is None
    assert 'Enter the saved source run' in desktop.caption.get()


def test_compact_layout_and_focus_preserve_settings(desktop):
    from dashboard.app import ViewResult
    assert not desktop.paths_panel.winfo_manager()
    assert not desktop.view_controls.winfo_manager()
    assert desktop.paths_panel.master is desktop.path_dialog
    assert desktop.path_dialog.state() == 'withdrawn'
    assert str(desktop.sidebar) not in desktop.pane.panes()
    desktop.source.set('saved-run-path')
    desktop.toggle_paths()
    assert desktop.paths_panel.winfo_manager() == 'pack'
    desktop.toggle_focus()
    assert desktop.focused
    assert not desktop.paths_panel.winfo_manager()
    assert str(desktop.sidebar) not in desktop.pane.panes()
    assert not desktop.caption_label.winfo_manager()
    assert not desktop.update_button.winfo_manager()
    assert not desktop.method_tabs.winfo_manager()
    # A new method figure must also render while its caption is hidden.
    desktop.applied = dict(view='Stored memories', memory_method='kmeans')
    desktop._display(ViewResult(lambda: charts.figure('Focus layout check')[0]))
    assert desktop.canvas is not None
    assert not desktop.caption_label.winfo_manager()
    desktop.toggle_focus()
    assert str(desktop.sidebar) not in desktop.pane.panes()
    assert desktop.method_tabs.winfo_manager() == 'pack'
    assert not desktop.view_controls.winfo_manager()
    assert desktop.caption_label.winfo_manager() == 'pack'
    assert desktop.source.get() == 'saved-run-path'
    # Setup stays reachable from focus mode, without losing entered paths.
    desktop.toggle_focus()
    desktop.toggle_paths()
    assert not desktop.focused and desktop.paths_visible
    assert desktop.source.get() == 'saved-run-path'
    # Advanced filters are optional and restore correctly after focusing a plot.
    desktop.view.set('Example inspector')
    desktop.toggle_advanced()
    assert str(desktop.sidebar) in desktop.pane.panes()
    desktop.toggle_focus()
    assert str(desktop.sidebar) not in desktop.pane.panes()
    assert not desktop.view_controls.winfo_manager()
    desktop.toggle_focus()
    assert str(desktop.sidebar) in desktop.pane.panes()
    desktop.toggle_advanced()
    assert str(desktop.sidebar) not in desktop.pane.panes()


def test_desktop_views_navigation_and_apply_button(service, desktop):
    desktop.loader = lambda *args, **kwargs: service
    desktop.source.set(str(service.source))
    desktop.load_button.invoke()
    wait_for_desktop(desktop)
    assert desktop.canvas is not None, desktop.caption.get()
    assert len(desktop.current_table)
    old = desktop.applied
    desktop.condition.set('Gaussian 0.1')
    desktop._dependent_filters()
    assert desktop.applied == old
    desktop.update_button.invoke()
    wait_for_desktop(desktop)
    assert desktop.applied['setting'].kind == 'gaussian'
    for view in ['Example inspector', 'Confusion matrices', 'Memory geometry', 'Sensitivity']:
        desktop.view.set(view)
        desktop.update_button.invoke()
        wait_for_desktop(desktop)
        assert desktop.canvas is not None, desktop.caption.get()
        if view == 'Example inspector':
            before = desktop.current_result.index
            desktop.next_button.invoke()
            wait_for_desktop(desktop)
            assert desktop.current_result.index == before+1
            assert len(desktop.current_table) == 5
    for view in ['Training', 'Computational cost']:
        desktop.view.set(view); desktop.update_button.invoke(); wait_for_desktop(desktop)
        assert desktop.current_figure is None
        assert desktop.caption.get().startswith('Unavailable:')
    # A failed attempt to load a different run clears the old chart and reader.
    def fail(*a, **kw): raise Unavailable('Missing source')
    desktop.loader = fail
    desktop.load_button.invoke(); wait_for_desktop(desktop)
    assert desktop.service is None and desktop.current_figure is None


def test_closing_during_work_does_not_wait_or_touch_destroyed_tk(desktop):
    gate = threading.Event()
    desktop._submit(lambda: gate.wait(5), lambda result: pytest.fail('Callback after close'))
    assert desktop.busy
    try:
        started = time.monotonic(); desktop.close()
        assert time.monotonic()-started < 1.
    finally:
        gate.set()


def test_memory_gallery_shows_actual_banks_and_explicit_center_proxies(service):
    before = hashes(service.source)
    for method in METHODS:
        bank = service.memory_bank(0, 8, method)
        assert bank['values'].shape == (80, 64)
        assert bank['images'].shape == (80, 1, 28, 28)
        assert np.bincount(bank['labels']).tolist() == [8]*10
        assert bank['proxy'] == (method=='kmeans')
        if method == 'kmeans':
            assert (bank['source_ids']==-1).all()
        else:
            np.testing.assert_array_equal(bank['source_ids'], bank['preview_source_ids'])
        np.testing.assert_array_equal(bank['images'], service.reader.reader.data[0][bank['preview_source_ids']].numpy())
        gallery = charts.memory_gallery(bank)
        assert len(gallery.memory_axes) == 80
        assert len(charts.memory_gallery(bank, digit=3).memory_axes) == 8
        detail = charts.memory_detail(bank, 0)
        np.testing.assert_array_equal(detail.axes[1].images[0].get_array(), bank['values'][0].reshape(8, 8))
    assert hashes(service.source) == before


def test_retrieval_walkthrough_is_exact_and_same_input_across_methods(service):
    before = hashes(service.source)
    setting = Setting('gaussian', .1, 8, 20., 2)
    source_id = None
    image = None
    for method in METHODS:
        detail = service.retrieval(0, setting, memory_method=method)
        bank = detail['bank']
        assert detail['states'].shape == (3, 64)
        assert detail['weights'].sum() == pytest.approx(1., abs=1e-6)
        np.testing.assert_allclose(detail['retrieved_vector'], detail['weights'] @ bank['values'], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(detail['states'][-1], detail['retrieved_vector'])
        assert detail['prediction'] == detail['sample']['methods'][method]['prediction']
        if source_id is None:
            source_id = detail['sample']['source_id']; image = detail['sample']['noisy'].copy()
        assert detail['sample']['source_id'] == source_id
        np.testing.assert_array_equal(detail['sample']['noisy'], image)
        assert detail['preview_source_id'] in service.reader._prepared['ids']['train']
        assert len(charts.retrieval_walkthrough(detail).axes) >= 12
    assert hashes(service.source) == before


def test_native_method_tabs_preserve_query_and_gallery_works_without_queries(service, desktop, monkeypatch):
    desktop.loader = lambda *args, **kwargs: service
    desktop.load_button.invoke(); wait_for_desktop(desktop)
    assert desktop.applied['view'] == 'Stored memories'
    assert len(desktop.current_table) == 80
    popup = desktop._memory_details(0)
    assert popup.winfo_exists()
    popup.destroy()
    desktop.view.set('Retrieval walkthrough')
    desktop.condition.set('Gaussian 0.1'); desktop._dependent_filters()
    desktop.update_button.invoke(); wait_for_desktop(desktop)
    original = desktop.current_result.detail['sample']
    for method in METHODS[1:]:
        desktop.method_tabs.select(METHODS.index(method)); desktop.root.update()
        wait_for_desktop(desktop)
        detail = desktop.current_result.detail
        assert detail['method'] == method, desktop.caption.get()
        assert detail['sample']['source_id'] == original['source_id']
        np.testing.assert_array_equal(detail['sample']['noisy'], original['noisy'])
    monkeypatch.setattr(service, 'settings', [])
    desktop.view.set('Stored memories'); desktop._dependent_filters()
    desktop.update_button.invoke(); wait_for_desktop(desktop)
    assert desktop.current_figure is not None, desktop.caption.get()
    assert len(desktop.current_table) == 80


def test_zero_setup_auto_load_fills_paths_and_displays_gallery(service, desktop, monkeypatch):
    from dashboard.discovery import AutoSelection
    selection = AutoSelection(service, service.source, Path('fixture-data'))
    monkeypatch.setattr('dashboard.discovery.find_and_load', lambda **kwargs: selection)
    desktop.auto_load()
    wait_for_desktop(desktop)
    assert desktop.service is service
    assert desktop.source.get() == str(service.source)
    assert desktop.data.get() == 'fixture-data'
    assert desktop.allow_smoke.get()
    assert 'SMOKE TEST' in desktop.root.title()
    assert desktop.canvas is not None
    assert len(desktop.current_table) == 80


def test_live_query_preview_read_and_navigation(service, desktop, monkeypatch):
    desktop.loader = lambda *args, **kwargs: service
    desktop.load_button.invoke(); wait_for_desktop(desktop)
    desktop.view.set('Live query'); desktop._dependent_filters()
    assert str(desktop.query_panel) in desktop.pane.panes()
    assert not desktop.view_controls.winfo_manager()
    assert desktop.home_nav.winfo_manager() == 'pack'
    assert desktop.update_button.cget('text') == 'Query all banks'
    assert not desktop.live_options.winfo_manager()
    assert not desktop.live_upload_fields.winfo_manager()
    assert desktop.live_query_button.pack_info()['side'] == 'left'
    desktop.toggle_query_options()
    assert desktop.live_options.winfo_manager() == 'pack'
    beta_before = desktop.beta.get()
    desktop.toggle_query_options()
    assert desktop.beta.get() == beta_before
    desktop.live_amount_slider.set(.42)
    assert float(desktop.live_level.get()) == pytest.approx(.42)
    desktop.live_level.set('0.23')
    assert desktop.live_amount_slider.get() == pytest.approx(.23)
    desktop.live_noise.set('Occlusion'); desktop._noise_changed()
    desktop.live_amount_slider.set(8.6)
    assert desktop.live_level.get() == '9'
    desktop.live_noise.set('Salt & pepper'); desktop._noise_changed()
    desktop.live_level.set('0.27')
    desktop.update_view(preview_only=True); wait_for_desktop(desktop)
    preview = desktop.current_result.detail['preview']
    assert desktop.current_result.detail['result'] is None
    assert preview['kind'] == 'salt_pepper'
    desktop.update_button.invoke(); wait_for_desktop(desktop)
    result = desktop.current_result.detail['result']
    np.testing.assert_array_equal(preview['noisy'], result['preview']['noisy'])
    assert set(result['methods']) == set(METHODS)
    assert not desktop.method_tabs.winfo_manager()
    assert desktop.canvas.get_tk_widget().master is desktop.live_plot_frame
    assert len(desktop._query_photos) == 2
    assert len(desktop.current_figure.axes) == 4
    noisy = result['preview']['noisy'].copy()
    desktop.result_mode.set('Attention weights'); desktop._live_mode_changed()
    assert len(desktop.current_figure.axes[0].patches) == 80
    np.testing.assert_array_equal(desktop.current_result.detail['result']['preview']['noisy'], noisy)
    desktop.next_button.invoke(); wait_for_desktop(desktop)
    assert desktop.current_result.index == 1
    assert desktop.live_index.get() == '1'
    desktop.toggle_focus()
    assert not desktop.query_panel.winfo_manager()
    desktop.toggle_focus()
    assert str(desktop.query_panel) in desktop.pane.panes()
    desktop.view.set('Stored memories'); desktop._dependent_filters()
    assert not desktop.query_panel.winfo_manager()
    desktop.update_button.invoke(); wait_for_desktop(desktop)
    assert desktop.current_figure is not None, desktop.caption.get()
    assert desktop.view_controls.winfo_manager() == 'pack'
    assert desktop.home_nav.winfo_manager() == 'pack'
