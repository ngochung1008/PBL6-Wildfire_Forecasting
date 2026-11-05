---
name: Wildfire Data Atlas
colors:
  primary: "#14624B"
  surface: "#FFFFFF"
  neutral: "#F3F5F4"
  on-surface: "#192924"
  muted: "#61716B"
  border: "#D8E2DD"
  gfs: "#D99238"
  snpp: "#D34B3A"
  noaa20: "#92529D"
typography:
  headline-md: {fontFamily: "Segoe UI, sans-serif", fontSize: 27px, fontWeight: 650, lineHeight: 1.2}
  body-md: {fontFamily: "Segoe UI, sans-serif", fontSize: 14px, fontWeight: 400, lineHeight: 1.55}
  label-sm: {fontFamily: "Consolas, monospace", fontSize: 11px, fontWeight: 400, lineHeight: 1.4}
spacing: {sm: 8px, md: 16px, lg: 24px}
rounded: {sm: 6px, md: 12px}
components:
  button-primary: {backgroundColor: "{colors.primary}", textColor: "{colors.surface}", rounded: "{rounded.sm}", padding: 12px}
---

## Overview
Vietnamese local data inspector for a student to understand real downloaded datasets. Buildless HTML, local Leaflet assets, actual observations only; no synthetic fire markers or mock weather.
## Colors
Light surface, forest green actions. Orange/purple/red and categorical land-cover colors distinguish datasets, with accompanying text and legends.
## Typography
System Segoe UI and Consolas avoid web-font dependencies.
## Layout
Three columns: dataset controls, map, selected data details. On narrow screens stack controls and details; map remains at least 420px high.
## Elevation & Depth
Thin borders and restrained shadows; map contrast remains primary.
## Shapes
6–12px corner radius, real buttons with visible focus and active states.
## Components
Dataset cards have individual toggles and a "Chỉ xem lớp này" action. Date slider and GFS variable selector affect actual downloaded records. Inspector shows raw and derived fields, provenance and missing-source states.

Named forest explorer opens with WorldCover, named protected boundaries and the national outline. Hover changes only polygon appearance and tooltip, never the camera. Click or keyboard search selects a polygon and fits its bounds. Source year and partial coverage stay visible. The named layer uses SVG paths above weather; hotspot points remain above polygons. Search matches names and provinces with or without Vietnamese accents. Mobile uses the same click/tap flow.

Hotspots use a shared SVG renderer so only the marker shapes receive pointer events; the surrounding pane leaves forest polygons selectable. Selecting a forest adds its layer if necessary and preserves the user's other visible layers. The forest explorer action also preserves existing layers. Hover previews never replace a pinned point or forest record. The explicit solo action remains exclusive.
## Do's and Don'ts
Show data acquisition date and observation/forecast times separately. Never imply hotspots are confirmed forest fires. State the WorldCover year and preview downsampling. Missing FIRMS credentials must remain explicit.
