"""3D Molecular Visualization Component powered by py3Dmol and WebGL."""

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple
try:
    import py3Dmol
except ImportError:
    py3Dmol = None

try:
    import streamlit.components.v1 as components
except ImportError:
    components = None
from energyinator.geometry import (
    parse_xyz,
    format_xyz,
    kabsch_align_xyz,
    align_xyz_on_triad,
    align_xyz_on_subset,
)


def render_3d_mol(
    xyz_str: str,
    style: str = 'ball_and_stick',
    show_labels: bool = True,
    spin: bool = False,
    surface_type: str = 'None',
    surface_opacity: float = 0.65,
    orbital_cube_data: str = None,
    orbital_isoval: float = 0.03,
    orbital_opacity: float = 0.75,
    height: int = 580
):
    """Generates and renders an interactive WebGL 3D molecular viewer with py3Dmol."""
    if py3Dmol is None or components is None:
        raise ImportError("py3Dmol and streamlit are required for 3D viewer rendering.")
    view = py3Dmol.view(width=None, height=height)
    view.addModel(xyz_str, "xyz")

    if style == 'stick':
        view.setStyle({'stick': {'radius': 0.16}})
    elif style == 'ball_and_stick':
        view.setStyle({'stick': {'radius': 0.12}, 'sphere': {'scale': 0.26}})
    elif style == 'sphere':
        view.setStyle({'sphere': {'scale': 0.8}})
    elif style == 'wireframe':
        view.setStyle({'line': {}})

    if surface_type == 'Van der Waals (VDW)':
        view.addSurface(py3Dmol.VDW, {'opacity': surface_opacity, 'color': 'white'})
    elif surface_type == 'Solvent-Accessible (SAS)':
        view.addSurface(py3Dmol.SAS, {'opacity': surface_opacity, 'color': '#38bdf8'})

    # Molecular orbital isosurface rendering (positive lobe in cyan/blue, negative lobe in coral/red)
    if orbital_cube_data:
        view.addVolumetricData(
            orbital_cube_data,
            "cube",
            {'isoval': float(orbital_isoval), 'color': '#2563eb', 'opacity': float(orbital_opacity)}
        )
        view.addVolumetricData(
            orbital_cube_data,
            "cube",
            {'isoval': -float(orbital_isoval), 'color': '#dc2626', 'opacity': float(orbital_opacity)}
        )

    if show_labels:
        symbols, coords = parse_xyz(xyz_str)
        for idx, (sym, pt) in enumerate(zip(symbols, coords)):
            view.addLabel(
                f"{sym}{idx}",
                {
                    'position': {'x': float(pt[0]), 'y': float(pt[1]), 'z': float(pt[2])},
                    'backgroundColor': 'rgba(15, 23, 42, 0.75)',
                    'fontColor': '#f8fafc',
                    'fontSize': 11
                }
            )

    view.zoomTo()
    if spin:
        view.spin(True)
    html = view._make_html()
    components.html(html, height=height + 20)


def render_3d_mol_overlay(ref_xyz_str: str, active_xyz_str: str, height: int = 580):
    """Renders two overlaid conformers in 3D: reference in semitransparent cyan, active aligned in CPK."""
    if py3Dmol is None or components is None:
        raise ImportError("py3Dmol and streamlit are required for 3D viewer rendering.")
    aligned_active = kabsch_align_xyz(ref_xyz_str, active_xyz_str)
    view = py3Dmol.view(width=None, height=height)

    # Model 0: Reference (cyan)
    view.addModel(ref_xyz_str, "xyz")
    view.setStyle({'model': 0}, {
        'stick': {'color': '#00bcd4', 'opacity': 0.40, 'radius': 0.12},
        'sphere': {'color': '#00bcd4', 'opacity': 0.40, 'scale': 0.22}
    })

    # Model 1: Aligned active conformer (CPK standard)
    view.addModel(aligned_active, "xyz")
    view.setStyle({'model': 1}, {
        'stick': {'radius': 0.15},
        'sphere': {'scale': 0.28}
    })

    view.zoomTo()
    html = view._make_html()
    components.html(html, height=height + 20)


def build_interactive_pes_html(
    angles: List[int],
    delta_kcalmol: List[Optional[float]],
    xyz_list: List[str],
    dihedral_atoms: Tuple[int, int, int, int],
    atom_names: List[str],
    min_idx: int = 0,
    title: str = "Torsional Potential Energy Curve",
    height: int = 540
) -> str:
    """Builds a self-contained HTML widget coupling Plotly 1D PES hover with 3Dmol.js frame updates."""
    if not angles or not xyz_list:
        return "<div>No data available for PES visualization.</div>"

    safe_min_idx = min(max(0, int(min_idx)), len(xyz_list) - 1)
    ref_xyz = xyz_list[safe_min_idx]
    triad = (dihedral_atoms[0], dihedral_atoms[1], dihedral_atoms[2])

    aligned_blocks: List[str] = []
    frame_coords: List[List[List[float]]] = []
    first_symbols: List[str] = []

    for ang, xyz in zip(angles, xyz_list):
        aligned_xyz = align_xyz_on_triad(ref_xyz, xyz, triad)
        syms, coords = parse_xyz(aligned_xyz)
        if not first_symbols and syms:
            first_symbols = syms
        aligned_blocks.append(format_xyz(syms, coords, comment=f"Angle {ang}"))
        frame_coords.append([[round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)] for pt in coords])

    multi_xyz = "\n".join(aligned_blocks) + "\n"
    labels = atom_names if len(atom_names) == len(first_symbols) else [f"{s}{i}" for i, s in enumerate(first_symbols)]

    payload = {
        "angles": [int(a) for a in angles],
        "deltas": [round(float(d), 4) if d is not None else None for d in delta_kcalmol],
        "multiXyz": multi_xyz,
        "frameCoords": frame_coords,
        "atomLabels": labels,
        "dihedralAtoms": [int(x) for x in dihedral_atoms],
        "minIdx": safe_min_idx,
        "title": title,
    }
    payload_json = json.dumps(payload).replace("</", "<\\/")

    uid = uuid.uuid4().hex[:10]
    plot_id = f"pes_plot_{uid}"
    mol_id = f"pes_mol_{uid}"
    slider_id = f"pes_slider_{uid}"
    badge_id = f"pes_badge_{uid}"
    play_id = f"pes_play_{uid}"
    hl_id = f"pes_hl_{uid}"
    lbl_id = f"pes_lbl_{uid}"
    reset_id = f"pes_reset_{uid}"
    err_id = f"pes_err_{uid}"

    viewer_height = max(320, int(height) - 96)

    return f"""
<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #e2e8f0;">
  <div id="{err_id}" style="display:none; background:#7f1d1d; color:#fecaca; padding:10px 14px; border-radius:8px; margin-bottom:8px; font-size:13px;"></div>
  <div style="display:flex; gap:14px; align-items:stretch; flex-wrap:wrap;">
    <div style="flex:1.35; min-width:340px; background:rgba(15,23,42,0.04); border:1px solid rgba(148,163,184,0.28); border-radius:10px; padding:6px;">
      <div id="{plot_id}" style="width:100%; height:{int(height)}px;"></div>
    </div>
    <div style="flex:1; min-width:300px; display:flex; flex-direction:column; gap:8px; background:rgba(15,23,42,0.04); border:1px solid rgba(148,163,184,0.28); border-radius:10px; padding:10px;">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <span style="font-weight:700; font-size:14px; color:#38bdf8;">Synchronized 3D Preview</span>
        <span id="{badge_id}" style="font-size:12.5px; font-weight:600; background:rgba(56,189,248,0.14); color:#0284c7; border:1px solid rgba(56,189,248,0.35); border-radius:6px; padding:3px 9px;"></span>
      </div>
      <div id="{mol_id}" style="position:relative; width:100%; height:{viewer_height}px; background:#ffffff; border-radius:8px; border:1px solid #cbd5e1; overflow:hidden;"></div>
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        <button id="{play_id}" type="button" style="cursor:pointer; border:none; border-radius:6px; padding:5px 11px; font-size:12px; font-weight:600; background:#0284c7; color:#ffffff;">Play</button>
        <input id="{slider_id}" type="range" min="0" max="{len(angles) - 1}" value="{safe_min_idx}" step="1" style="flex:1; min-width:110px; accent-color:#0284c7; cursor:pointer;" />
        <button id="{reset_id}" type="button" style="cursor:pointer; border:1px solid rgba(148,163,184,0.5); border-radius:6px; padding:4px 9px; font-size:12px; font-weight:600; background:transparent; color:#64748b;">Reset view</button>
      </div>
      <div style="display:flex; align-items:center; gap:14px; font-size:12px; color:#64748b; flex-wrap:wrap;">
        <label style="display:inline-flex; align-items:center; gap:5px; cursor:pointer;">
          <input id="{hl_id}" type="checkbox" checked /> Highlight dihedral
        </label>
        <label style="display:inline-flex; align-items:center; gap:5px; cursor:pointer;">
          <input id="{lbl_id}" type="checkbox" checked /> Atom labels
        </label>
      </div>
    </div>
  </div>
</div>

<script>
(function() {{
  const data = {payload_json};
  const errEl = document.getElementById("{err_id}");
  const plotEl = document.getElementById("{plot_id}");
  const molEl = document.getElementById("{mol_id}");
  const sliderEl = document.getElementById("{slider_id}");
  const badgeEl = document.getElementById("{badge_id}");
  const playBtn = document.getElementById("{play_id}");
  const hlChk = document.getElementById("{hl_id}");
  const lblChk = document.getElementById("{lbl_id}");
  const resetBtn = document.getElementById("{reset_id}");

  let activeIdx = data.minIdx;
  let viewer = null;
  let plotReady = false;
  let playTimer = null;

  function loadScriptOnce(url, globalCheck) {{
    return new Promise((resolve, reject) => {{
      if (globalCheck()) {{
        resolve();
        return;
      }}
      const existing = document.querySelector('script[data-pes-src="' + url + '"]');
      if (existing) {{
        existing.addEventListener("load", () => resolve());
        existing.addEventListener("error", () => reject(new Error("Unable to load " + url)));
        return;
      }}
      const tag = document.createElement("script");
      tag.src = url;
      tag.async = true;
      tag.setAttribute("data-pes-src", url);
      tag.onload = () => resolve();
      tag.onerror = () => reject(new Error("Unable to load " + url));
      document.head.appendChild(tag);
    }});
  }}

  function formatBadge(idx) {{
    const ang = data.angles[idx];
    const d = data.deltas[idx];
    const dStr = (d === null || d === undefined) ? "N/A" : Number(d).toFixed(2) + " kcal/mol";
    badgeEl.textContent = "Angle: " + ang + "°  |  ΔE: " + dStr;
  }}

  function applyMolStyles() {{
    if (!viewer) return;
    viewer.setStyle({{}}, {{ stick: {{ radius: 0.12 }}, sphere: {{ scale: 0.25 }} }});
    if (hlChk.checked) {{
      viewer.setStyle(
        {{ index: data.dihedralAtoms }},
        {{ stick: {{ radius: 0.18, color: "#f59e0b" }}, sphere: {{ scale: 0.34, color: "#f59e0b" }} }}
      );
    }}
  }}

  function refreshLabels(idx) {{
    if (!viewer) return;
    viewer.removeAllLabels();
    if (!lblChk.checked) return;
    const coords = data.frameCoords[idx] || [];
    for (let i = 0; i < coords.length; i++) {{
      const pt = coords[i];
      const isDih = hlChk.checked && data.dihedralAtoms.indexOf(i) !== -1;
      viewer.addLabel(data.atomLabels[i] || ("A" + i), {{
        position: {{ x: pt[0], y: pt[1], z: pt[2] }},
        backgroundColor: isDih ? "rgba(217, 119, 6, 0.88)" : "rgba(15, 23, 42, 0.72)",
        fontColor: "#f8fafc",
        fontSize: 10
      }});
    }}
  }}

  function setActiveFrame(idx) {{
    if (idx < 0 || idx >= data.angles.length) return;
    activeIdx = idx;
    sliderEl.value = String(idx);
    formatBadge(idx);

    if (viewer) {{
      viewer.setFrame(idx);
      refreshLabels(idx);
      viewer.render();
    }}

    if (plotReady && window.Plotly) {{
      const ang = data.angles[idx];
      const d = data.deltas[idx];
      window.Plotly.restyle(plotEl, {{
        x: [[ang]],
        y: [[d !== null && d !== undefined ? d : 0]]
      }}, [2]);
      window.Plotly.relayout(plotEl, {{
        "shapes[0].x0": ang,
        "shapes[0].x1": ang
      }});
    }}
  }}

  function stopPlay() {{
    if (playTimer !== null) {{
      clearInterval(playTimer);
      playTimer = null;
      playBtn.textContent = "Play";
    }}
  }}

  playBtn.addEventListener("click", () => {{
    if (playTimer !== null) {{
      stopPlay();
      return;
    }}
    playBtn.textContent = "Pause";
    playTimer = setInterval(() => {{
      const next = (activeIdx + 1) % data.angles.length;
      setActiveFrame(next);
    }}, 120);
  }});

  sliderEl.addEventListener("input", () => {{
    stopPlay();
    setActiveFrame(parseInt(sliderEl.value, 10));
  }});

  hlChk.addEventListener("change", () => {{
    applyMolStyles();
    refreshLabels(activeIdx);
    if (viewer) viewer.render();
  }});

  lblChk.addEventListener("change", () => {{
    refreshLabels(activeIdx);
    if (viewer) viewer.render();
  }});

  resetBtn.addEventListener("click", () => {{
    if (viewer) {{
      viewer.zoomTo();
      viewer.render();
    }}
  }});

  formatBadge(activeIdx);

  Promise.all([
    loadScriptOnce("https://cdn.plot.ly/plotly-2.35.2.min.js", () => typeof window.Plotly !== "undefined"),
    loadScriptOnce("https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js", () => typeof window.$3Dmol !== "undefined")
  ]).then(() => {{
    // 1. Initialize 3Dmol viewer with all aligned frames
    viewer = window.$3Dmol.createViewer(molEl, {{ backgroundColor: "white" }});
    viewer.addModelsAsFrames(data.multiXyz, "xyz");
    applyMolStyles();
    viewer.setFrame(activeIdx);
    refreshLabels(activeIdx);
    viewer.zoomTo();
    viewer.render();

    // 2. Initialize Plotly curve
    const minAng = data.angles[data.minIdx];
    const minVal = data.deltas[data.minIdx] !== null ? data.deltas[data.minIdx] : 0;
    const initAng = data.angles[activeIdx];
    const initVal = data.deltas[activeIdx] !== null ? data.deltas[activeIdx] : 0;

    const traces = [
      {{
        x: data.angles,
        y: data.deltas,
        type: "scatter",
        mode: "lines+markers",
        name: "Energy Profile",
        line: {{ color: "#38bdf8", width: 2.5 }},
        marker: {{ size: 7, color: "#0ea5e9" }},
        hovertemplate: "Angle: %{{x}}°<br>ΔE: %{{y:.2f}} kcal/mol<extra></extra>"
      }},
      {{
        x: [minAng],
        y: [minVal],
        type: "scatter",
        mode: "markers",
        name: "Global Minimum",
        marker: {{ symbol: "star", size: 14, color: "#10b981", line: {{ color: "#ffffff", width: 1.5 }} }},
        hovertemplate: "Global Minimum: %{{x}}° (%{{y:.2f}} kcal/mol)<extra></extra>"
      }},
      {{
        x: [initAng],
        y: [initVal],
        type: "scatter",
        mode: "markers",
        name: "Active 3D Frame",
        marker: {{ symbol: "circle", size: 12, color: "#f59e0b", line: {{ color: "#ffffff", width: 2 }} }},
        hoverinfo: "skip"
      }}
    ];

    const layout = {{
      title: {{ text: data.title, font: {{ size: 14 }} }},
      xaxis: {{ title: "Dihedral Angle (°)", tickmode: "linear", tick0: 0, dtick: 30, range: [-5, 365] }},
      yaxis: {{ title: "Relative ΔE (kcal/mol)" }},
      hovermode: "x",
      margin: {{ l: 52, r: 20, t: 46, b: 48 }},
      legend: {{ orientation: "h", y: -0.18 }},
      shapes: [{{
        type: "line",
        x0: initAng,
        x1: initAng,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: {{ color: "#f59e0b", width: 1.5, dash: "dot" }}
      }}]
    }};

    window.Plotly.newPlot(plotEl, traces, layout, {{ responsive: true, displaylogo: false }}).then(() => {{
      plotReady = true;
      plotEl.on("plotly_hover", (ev) => {{
        if (!ev || !ev.points || !ev.points.length) return;
        const pt = ev.points[0];
        let idx = data.angles.indexOf(Number(pt.x));
        if (idx === -1 && pt.curveNumber === 0 && typeof pt.pointIndex === "number") {{
          idx = pt.pointIndex;
        }}
        if (idx !== -1 && idx !== activeIdx) {{
          stopPlay();
          setActiveFrame(idx);
        }}
      }});
      plotEl.on("plotly_click", (ev) => {{
        if (!ev || !ev.points || !ev.points.length) return;
        const pt = ev.points[0];
        const idx = data.angles.indexOf(Number(pt.x));
        if (idx !== -1) {{
          stopPlay();
          setActiveFrame(idx);
        }}
      }});
    }});
  }}).catch((err) => {{
    errEl.style.display = "block";
    errEl.textContent = "Error loading interactive PES viewer: " + (err && err.message ? err.message : err);
  }});
}})();
</script>
"""


def render_interactive_pes_viewer(
    angles: List[int],
    delta_kcalmol: List[Optional[float]],
    xyz_list: List[str],
    dihedral_atoms: Tuple[int, int, int, int],
    atom_names: List[str],
    min_idx: int = 0,
    title: str = "Torsional Potential Energy Curve",
    height: int = 540
):
    """Renders the synchronized Plotly PES curve + 3Dmol.js conformer viewer in Streamlit."""
    if components is None:
        raise ImportError("streamlit is required for interactive viewer rendering.")
    html = build_interactive_pes_html(
        angles=angles,
        delta_kcalmol=delta_kcalmol,
        xyz_list=xyz_list,
        dihedral_atoms=dihedral_atoms,
        atom_names=atom_names,
        min_idx=min_idx,
        title=title,
        height=height
    )
    components.html(html, height=height + 65)


def build_interactive_ring_html(
    coords_x: List[float],
    delta_kcalmol: List[Optional[float]],
    xyz_list: List[str],
    ring_atoms: List[int],
    atom_names: List[str],
    min_idx: int = 0,
    title: str = "Ring Energy Profile",
    x_axis_title: str = "Conformational Coordinate (°)",
    pseudo_x: Optional[List[float]] = None,
    pseudo_delta_kcalmol: Optional[List[Optional[float]]] = None,
    pseudo_xyz_list: Optional[List[str]] = None,
    annotations: Optional[List[Dict[str, Any]]] = None,
    height: int = 540
) -> str:
    """Builds an interactive HTML widget coupling 1D/dual-branch ring inversion curves with 3Dmol.js."""
    if not coords_x or not xyz_list:
        return "<div>No data available for ring visualization.</div>"

    safe_min_idx = min(max(0, int(min_idx)), len(xyz_list) - 1)
    ref_xyz = xyz_list[safe_min_idx]
    ring_list = [int(a) for a in ring_atoms]

    pseudo_x = list(pseudo_x or [])
    pseudo_delta = list(pseudo_delta_kcalmol or [])
    pseudo_xyz = list(pseudo_xyz_list or [])
    has_pseudo = bool(pseudo_x and pseudo_delta and pseudo_xyz and len(pseudo_x) == len(pseudo_xyz))

    aligned_blocks: List[str] = []
    frame_coords: List[List[List[float]]] = []
    first_symbols: List[str] = []

    all_xyz = list(xyz_list) + (pseudo_xyz if has_pseudo else [])
    for idx_f, xyz in enumerate(all_xyz):
        aligned_xyz = align_xyz_on_subset(ref_xyz, xyz, ring_list)
        syms, coords = parse_xyz(aligned_xyz)
        if not first_symbols and syms:
            first_symbols = syms
        aligned_blocks.append(format_xyz(syms, coords, comment=f"RingFrame {idx_f}"))
        frame_coords.append([[round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)] for pt in coords])

    multi_xyz = "\n".join(aligned_blocks) + "\n"
    labels = atom_names if len(atom_names) == len(first_symbols) else [f"{s}{i}" for i, s in enumerate(first_symbols)]

    main_count = len(xyz_list)
    total_frames = len(all_xyz)

    payload = {
        "mainX": [round(float(x), 2) for x in coords_x],
        "mainY": [round(float(y), 4) if y is not None else None for y in delta_kcalmol],
        "pseudoX": [round(float(x), 2) for x in pseudo_x] if has_pseudo else [],
        "pseudoY": [round(float(y), 4) if y is not None else None for y in pseudo_delta] if has_pseudo else [],
        "hasPseudo": has_pseudo,
        "mainCount": main_count,
        "totalFrames": total_frames,
        "multiXyz": multi_xyz,
        "frameCoords": frame_coords,
        "atomLabels": labels,
        "ringAtoms": ring_list,
        "minIdx": safe_min_idx,
        "title": title,
        "xAxisTitle": x_axis_title,
        "annotations": annotations or [],
    }
    payload_json = json.dumps(payload).replace("</", "<\\/")

    uid = uuid.uuid4().hex[:10]
    plot_id = f"ring_plot_{uid}"
    mol_id = f"ring_mol_{uid}"
    slider_id = f"ring_slider_{uid}"
    badge_id = f"ring_badge_{uid}"
    play_id = f"ring_play_{uid}"
    hl_id = f"ring_hl_{uid}"
    lbl_id = f"ring_lbl_{uid}"
    reset_id = f"ring_reset_{uid}"
    err_id = f"ring_err_{uid}"

    viewer_height = max(320, int(height) - 96)

    return f"""
<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #e2e8f0;">
  <div id="{err_id}" style="display:none; background:#7f1d1d; color:#fecaca; padding:10px 14px; border-radius:8px; margin-bottom:8px; font-size:13px;"></div>
  <div style="display:flex; gap:14px; align-items:stretch; flex-wrap:wrap;">
    <div style="flex:1.35; min-width:340px; background:rgba(15,23,42,0.04); border:1px solid rgba(148,163,184,0.28); border-radius:10px; padding:6px;">
      <div id="{plot_id}" style="width:100%; height:{int(height)}px;"></div>
    </div>
    <div style="flex:1; min-width:300px; display:flex; flex-direction:column; gap:8px; background:rgba(15,23,42,0.04); border:1px solid rgba(148,163,184,0.28); border-radius:10px; padding:10px;">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
        <span style="font-weight:700; font-size:14px; color:#ec4899;">Synchronized 3D Ring Preview</span>
        <span id="{badge_id}" style="font-size:12px; font-weight:600; background:rgba(236,72,153,0.12); color:#db2777; border:1px solid rgba(236,72,153,0.35); border-radius:6px; padding:3px 9px;"></span>
      </div>
      <div id="{mol_id}" style="position:relative; width:100%; height:{viewer_height}px; background:#ffffff; border-radius:8px; border:1px solid #cbd5e1; overflow:hidden;"></div>
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        <button id="{play_id}" type="button" style="cursor:pointer; border:none; border-radius:6px; padding:5px 11px; font-size:12px; font-weight:600; background:#db2777; color:#ffffff;">Play</button>
        <input id="{slider_id}" type="range" min="0" max="{total_frames - 1}" value="{safe_min_idx}" step="1" style="flex:1; min-width:110px; accent-color:#db2777; cursor:pointer;" />
        <button id="{reset_id}" type="button" style="cursor:pointer; border:1px solid rgba(148,163,184,0.5); border-radius:6px; padding:4px 9px; font-size:12px; font-weight:600; background:transparent; color:#64748b;">Reset view</button>
      </div>
      <div style="display:flex; align-items:center; gap:14px; font-size:12px; color:#64748b; flex-wrap:wrap;">
        <label style="display:inline-flex; align-items:center; gap:5px; cursor:pointer;">
          <input id="{hl_id}" type="checkbox" checked /> Highlight ring
        </label>
        <label style="display:inline-flex; align-items:center; gap:5px; cursor:pointer;">
          <input id="{lbl_id}" type="checkbox" checked /> Atom labels
        </label>
      </div>
    </div>
  </div>
</div>

<script>
(function() {{
  const data = {payload_json};
  const errEl = document.getElementById("{err_id}");
  const plotEl = document.getElementById("{plot_id}");
  const molEl = document.getElementById("{mol_id}");
  const sliderEl = document.getElementById("{slider_id}");
  const badgeEl = document.getElementById("{badge_id}");
  const playBtn = document.getElementById("{play_id}");
  const hlChk = document.getElementById("{hl_id}");
  const lblChk = document.getElementById("{lbl_id}");
  const resetBtn = document.getElementById("{reset_id}");

  let activeIdx = data.minIdx;
  let viewer = null;
  let plotReady = false;
  let playTimer = null;

  function loadScriptOnce(url, globalCheck) {{
    return new Promise((resolve, reject) => {{
      if (globalCheck()) {{
        resolve();
        return;
      }}
      const existing = document.querySelector('script[data-pes-src="' + url + '"]');
      if (existing) {{
        existing.addEventListener("load", () => resolve());
        existing.addEventListener("error", () => reject(new Error("Impossibile caricare " + url)));
        return;
      }}
      const tag = document.createElement("script");
      tag.src = url;
      tag.async = true;
      tag.setAttribute("data-pes-src", url);
      tag.onload = () => resolve();
      tag.onerror = () => reject(new Error("Impossibile caricare " + url));
      document.head.appendChild(tag);
    }});
  }}

  function getPointCoords(frameIdx) {{
    if (frameIdx < data.mainCount) {{
      return {{
        branch: data.hasPseudo ? "Inversion" : "Scan",
        x: data.mainX[frameIdx],
        y: data.mainY[frameIdx]
      }};
    }}
    const pIdx = frameIdx - data.mainCount;
    return {{
      branch: "Pseudorotation",
      x: data.pseudoX[pIdx],
      y: data.pseudoY[pIdx]
    }};
  }}

  function formatBadge(frameIdx) {{
    const pt = getPointCoords(frameIdx);
    const yStr = (pt.y === null || pt.y === undefined) ? "N/A" : Number(pt.y).toFixed(2) + " kcal/mol";
    badgeEl.textContent = pt.branch + " | " + pt.x + "° | ΔE: " + yStr;
  }}

  function applyMolStyles() {{
    if (!viewer) return;
    viewer.setStyle({{}}, {{ stick: {{ radius: 0.12 }}, sphere: {{ scale: 0.24 }} }});
    if (hlChk.checked) {{
      viewer.setStyle(
        {{ index: data.ringAtoms }},
        {{ stick: {{ radius: 0.18, color: "#2563eb" }}, sphere: {{ scale: 0.32, color: "#3b82f6" }} }}
      );
    }}
  }}

  function refreshLabels(frameIdx) {{
    if (!viewer) return;
    viewer.removeAllLabels();
    if (!lblChk.checked) return;
    const coords = data.frameCoords[frameIdx] || [];
    for (let i = 0; i < coords.length; i++) {{
      const pt = coords[i];
      const inRing = hlChk.checked && data.ringAtoms.indexOf(i) !== -1;
      viewer.addLabel(data.atomLabels[i] || ("A" + i), {{
        position: {{ x: pt[0], y: pt[1], z: pt[2] }},
        backgroundColor: inRing ? "rgba(37, 99, 235, 0.85)" : "rgba(15, 23, 42, 0.70)",
        fontColor: "#f8fafc",
        fontSize: 10
      }});
    }}
  }}

  function setActiveFrame(frameIdx) {{
    if (frameIdx < 0 || frameIdx >= data.totalFrames) return;
    activeIdx = frameIdx;
    sliderEl.value = String(frameIdx);
    formatBadge(frameIdx);

    if (viewer) {{
      viewer.setFrame(frameIdx);
      refreshLabels(frameIdx);
      viewer.render();
    }}

    if (plotReady && window.Plotly) {{
      const pt = getPointCoords(frameIdx);
      const markerTraceIdx = data.hasPseudo ? 2 : 1;
      const dotColor = (frameIdx >= data.mainCount) ? "#06b6d4" : "#f59e0b";
      window.Plotly.restyle(plotEl, {{
        x: [[pt.x]],
        y: [[pt.y !== null && pt.y !== undefined ? pt.y : 0]],
        "marker.color": [dotColor]
      }}, [markerTraceIdx]);
      window.Plotly.relayout(plotEl, {{
        "shapes[0].x0": pt.x,
        "shapes[0].x1": pt.x
      }});
    }}
  }}

  function stopPlay() {{
    if (playTimer !== null) {{
      clearInterval(playTimer);
      playTimer = null;
      playBtn.textContent = "Play";
    }}
  }}

  playBtn.addEventListener("click", () => {{
    if (playTimer !== null) {{
      stopPlay();
      return;
    }}
    playBtn.textContent = "Pause";
    playTimer = setInterval(() => {{
      const next = (activeIdx + 1) % data.totalFrames;
      setActiveFrame(next);
    }}, 130);
  }});

  sliderEl.addEventListener("input", () => {{
    stopPlay();
    setActiveFrame(parseInt(sliderEl.value, 10));
  }});

  hlChk.addEventListener("change", () => {{
    applyMolStyles();
    refreshLabels(activeIdx);
    if (viewer) viewer.render();
  }});

  lblChk.addEventListener("change", () => {{
    refreshLabels(activeIdx);
    if (viewer) viewer.render();
  }});

  resetBtn.addEventListener("click", () => {{
    if (viewer) {{
      viewer.zoomTo();
      viewer.render();
    }}
  }});

  formatBadge(activeIdx);

  Promise.all([
    loadScriptOnce("https://cdn.plot.ly/plotly-2.35.2.min.js", () => typeof window.Plotly !== "undefined"),
    loadScriptOnce("https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js", () => typeof window.$3Dmol !== "undefined")
  ]).then(() => {{
    viewer = window.$3Dmol.createViewer(molEl, {{ backgroundColor: "white" }});
    viewer.addModelsAsFrames(data.multiXyz, "xyz");
    applyMolStyles();
    viewer.setFrame(activeIdx);
    refreshLabels(activeIdx);
    viewer.zoomTo();
    viewer.render();

    const traces = [
      {{
        x: data.mainX,
        y: data.mainY,
        type: "scatter",
        mode: "lines+markers",
        name: data.hasPseudo ? "Inversion (Chair → Half-Chair → Twist)" : "Endocyclic Profile",
        line: {{ color: "#ec4899", width: 3, shape: "spline" }},
        marker: {{ size: 6, color: "#db2777" }},
        hovertemplate: (data.hasPseudo ? "Inversion" : "Angle") + ": %{{x}}°<br>ΔE: %{{y:.2f}} kcal/mol<extra></extra>"
      }}
    ];

    if (data.hasPseudo) {{
      traces.push({{
        x: data.pseudoX,
        y: data.pseudoY,
        type: "scatter",
        mode: "lines+markers",
        name: "Pseudorotation (Twist ↔ Boat)",
        line: {{ color: "#06b6d4", width: 2.5, dash: "dot", shape: "spline" }},
        marker: {{ size: 6, color: "#0891b2" }},
        hovertemplate: "Pseudorotation: %{{x}}°<br>ΔE: %{{y:.2f}} kcal/mol<extra></extra>"
      }});
    }}

    const initPt = getPointCoords(activeIdx);
    traces.push({{
      x: [initPt.x],
      y: [initPt.y !== null && initPt.y !== undefined ? initPt.y : 0],
      type: "scatter",
      mode: "markers",
      name: "Active 3D Frame",
      marker: {{ symbol: "circle", size: 13, color: "#f59e0b", line: {{ color: "#ffffff", width: 2 }} }},
      hoverinfo: "skip"
    }});

    const layoutAnnotations = (data.annotations || []).map((a) => ({{
      x: a.x,
      y: a.y,
      text: a.text,
      showarrow: true,
      arrowhead: 2,
      ax: a.ax || 0,
      ay: a.ay || -28,
      font: {{ size: 11, color: a.color || "#0f172a" }},
      bgcolor: "rgba(255,255,255,0.85)",
      bordercolor: a.color || "#94a3b8",
      borderwidth: 1,
      borderpad: 3
    }}));

    const layout = {{
      title: {{ text: data.title, font: {{ size: 14 }} }},
      xaxis: {{ title: data.xAxisTitle }},
      yaxis: {{ title: "Relative ΔE (kcal/mol)" }},
      hovermode: "closest",
      margin: {{ l: 52, r: 20, t: 46, b: 56 }},
      legend: {{ orientation: "h", y: -0.20 }},
      annotations: layoutAnnotations,
      shapes: [{{
        type: "line",
        x0: initPt.x,
        x1: initPt.x,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: {{ color: "#f59e0b", width: 1.5, dash: "dot" }}
      }}]
    }};

    window.Plotly.newPlot(plotEl, traces, layout, {{ responsive: true, displaylogo: false }}).then(() => {{
      plotReady = true;
      function handlePlotEvent(ev) {{
        if (!ev || !ev.points || !ev.points.length) return;
        const pt = ev.points[0];
        let frameIdx = -1;
        if (pt.curveNumber === 0 && typeof pt.pointIndex === "number") {{
          frameIdx = pt.pointIndex;
        }} else if (data.hasPseudo && pt.curveNumber === 1 && typeof pt.pointIndex === "number") {{
          frameIdx = data.mainCount + pt.pointIndex;
        }}
        if (frameIdx >= 0 && frameIdx < data.totalFrames && frameIdx !== activeIdx) {{
          stopPlay();
          setActiveFrame(frameIdx);
        }}
      }}
      plotEl.on("plotly_hover", handlePlotEvent);
      plotEl.on("plotly_click", handlePlotEvent);
    }});
  }}).catch((err) => {{
    errEl.style.display = "block";
    errEl.textContent = "Error loading interactive ring viewer: " + (err && err.message ? err.message : err);
  }});
}})();
</script>
"""


def render_interactive_ring_viewer(
    coords_x: List[float],
    delta_kcalmol: List[Optional[float]],
    xyz_list: List[str],
    ring_atoms: List[int],
    atom_names: List[str],
    min_idx: int = 0,
    title: str = "Ring Energy Profile",
    x_axis_title: str = "Conformational Coordinate (°)",
    pseudo_x: Optional[List[float]] = None,
    pseudo_delta_kcalmol: Optional[List[Optional[float]]] = None,
    pseudo_xyz_list: Optional[List[str]] = None,
    annotations: Optional[List[Dict[str, Any]]] = None,
    height: int = 540
):
    """Renders the synchronized Plotly ring inversion/puckering plot + 3Dmol.js viewer in Streamlit."""
    if components is None:
        raise ImportError("streamlit is required for interactive viewer rendering.")
    html = build_interactive_ring_html(
        coords_x=coords_x,
        delta_kcalmol=delta_kcalmol,
        xyz_list=xyz_list,
        ring_atoms=ring_atoms,
        atom_names=atom_names,
        min_idx=min_idx,
        title=title,
        x_axis_title=x_axis_title,
        pseudo_x=pseudo_x,
        pseudo_delta_kcalmol=pseudo_delta_kcalmol,
        pseudo_xyz_list=pseudo_xyz_list,
        annotations=annotations,
        height=height
    )
    components.html(html, height=height + 70)
