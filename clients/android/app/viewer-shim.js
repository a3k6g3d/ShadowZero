    // The phone's side of the page's 3-D viewer (assets/viewer.html: this file after the viewer cut from ui.rs).  The app closes the window and
    // saves pictures (a web view cannot download them); __MODEL__ is the file to open, put in by the app.
    v3dClose = function () { window.ShadowApp.close(); };
    v3dSave = function () {
      if (!v3d || !v3d.model) return;
      const aspect = Math.max(0.5, Math.min(2.0, v3d.stage.clientWidth / Math.max(1, v3d.stage.clientHeight)));
      const w = aspect >= 1 ? 2400 : Math.round(2400 * aspect), h = aspect >= 1 ? Math.round(2400 / aspect) : 2400;
      window.ShadowApp.savePng(paintModel(v3d.model, v3d.view, w, h, 2).toDataURL('image/png'), v3d.model.name.replace(/\.[^.]+$/, '') + '_view.png');
    };
    openViewer('__MODEL__').then(() => {
      document.querySelector('.v3d-help').textContent = 'Drag to rotate · two fingers to zoom and move · Fit to reset';
    });
