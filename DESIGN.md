# Twin Desk design

Twin Desk answers one support question twice, by baseline RAG and by the RAG + LoRA hybrid, on the same
evidence. The look is "lightbox and ink": a lilac-grey page, white cards, an aubergine header, and two system
colours that never change meaning.

## Tokens (`web/css/tokens.css`)

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--bg` / `--surface` / `--surface-2` | `#f6f3f7` / `#ffffff` / `#efeaf2` | `#130d18` / `#1b1420` / `#261c2d` | page, cards, wells |
| `--ink` / `--ink-2` | `#1d1824` / `#51475c` | `#f1eaf5` / `#b9aac6` | text (AA on every surface) |
| `--nav` | `#1e1428` | `#0d0812` | header |
| `--base` (text `--base-ink`) | `#2b64c4` (`#1f4fa3`) | `#6a96ea` (`#8fb2f4`) | rag-base, always blue, circle |
| `--lora` (text `--lora-ink`) | `#c2185b` (`#a3134f`) | `#ec5a97` (`#f58ab6`) | rag-lora, always raspberry, square |
| `--accent` | `#a3134f` | `#ec5a97` | buttons, pressed chips |
| `--good` / `--warn` / `--bad` | `#17663f` / `#8a5300` / `#b3261e` | `#5fd09a` / `#f0b45a` / `#ff8d84` | answered / abstained / rejected, always with a symbol and a word |
| `--c-sup` / `--c-unsup` | `#0f7a5a` / `#b45309` | `#2aae83` / `#d6822a` | scatter classes (circle vs diamond) |

Type: Bricolage Grotesque (headings, display), Figtree (text), DM Mono (ids, numbers). All self-hosted woff2 in
`web/assets/fonts` (SIL OFL, licences alongside); no CDN. Scale 12/14/16/20/28/40 px, root size grows at 1700 and
2200 px so the full-width layout stays readable on large screens. Spacing is an 8 px scale (4, 8, 16, 24, 32, 48);
radius 8 px. Distinct from the other projects (Inter/Space Grotesk, Fraunces/Atkinson, system stack).

## Charts

The two system colours (and the scatter classes) were checked with the dataviz skill's `validate_palette.js`:

```
node validate_palette.js "#2b64c4,#c2185b" --mode light                      -> ALL CHECKS PASS
node validate_palette.js "#6a96ea,#ec5a97" --mode dark  --surface "#1b1420"  -> ALL CHECKS PASS (also #6c97ec,#e8578f)
node validate_palette.js "#0f7a5a,#b45309" --mode light                      -> ALL CHECKS PASS
node validate_palette.js "#2aae83,#d6822a" --mode dark  --surface "#1b1420"  -> ALL CHECKS PASS
```

Colour is never the only channel: status uses a symbol and a word, scatter classes use shape (circle, diamond,
outlined square), systems use dot shape (circle vs square) and a name. Both charts have a "Show as table" toggle
and focusable points with tooltips.

## Layout and motion

Full-width grid with `main { padding: 24px }`; evidence cards `auto-fit` (min 300 px), twin cards two columns
above 820 px and one below. Checked at 1920, 1440, 1366 and 390 px (`scripts/shoot.mjs` reports horizontal overflow
and console or CSP errors).

One themed animation: the **twins swap places** (a blue circle and a raspberry square trade places) while a model
works, and the finished answer cards are **dealt in from the middle**. Only `transform` and `opacity` move.
Skeleton shimmer shows while evidence or models load. `prefers-reduced-motion` turns every animation off.

## Safety in the UI

- CSP `default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; connect-src 'self'; object-src 'none';
  base-uri 'none'; frame-ancestors 'none'` and no inline script or style attribute anywhere. Dynamic geometry is set
  through the CSSOM, which the policy allows.
- Model and user text is only added with `textContent` / text nodes (`web/js/dom.js`); there is no `innerHTML`.
- Questions are capped (300 characters after cleaning) and stripped of control, zero-width and bidi characters on the
  server (`src/textclean.py`).
- One generation at a time (a second request gets 429 with `Retry-After`), plus a sliding per-minute cap.

## Accessibility

Skip link, landmarks, tabs are real links with `aria-current`, visible 3 px focus ring, 40 to 48 px targets,
`aria-live` regions for status and results, `aria-busy` while working, SVG charts with title and description,
chips are toggle buttons with `aria-pressed`, `<details>` for expandable cases.
