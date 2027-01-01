# Edu Gonzalo Almorox: consulting website

Source of [edugonalmo.netlify.app](https://edugonalmo.netlify.app), built with [Quarto](https://quarto.org/).

- `index.qmd`, `services.qmd`, `work.qmd`, `about.qmd`, `contact.qmd`: commercial pages
- `insights.qmd`, `posts/`: articles
- `theme/site.scss`: design tokens and components, explained in `DESIGN.md`
- `_redirects`: old article addresses
- `BACKLOG.md`: prioritised tasks and open items

## Publish

Netlify serves the committed `_site` folder from `main` and does not build anything.

1. Run `quarto render`. Articles reuse the results in `_freeze`, so R and Python are not needed.
2. Commit the sources together with `_site`.
3. Open a pull request to `main` and check the deploy preview.
