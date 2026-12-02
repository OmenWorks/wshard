# WShard webpage

Single-file static site for WShard (`index.html`).

`index.html` is self-contained: the markdown source is embedded as a `<script
type="text/markdown">` block and rendered client-side with `marked.js` from
jsDelivr. The embedded copy is hand-trimmed, not generated, so editing
`README.md` does not automatically update the site. Re-check the embed by hand
when a claim or a benchmark number changes.

Open them directly in a browser:

```bash
xdg-open web/index.html
# or:
python -m http.server -d web 8080  # http://localhost:8080
```

Or deploy as static files (GitHub Pages, Netlify, Cloudflare Pages — the
whole `web/` directory is a publishable artifact).
