# Consulting site backlog

One list, in priority order. Each task has a check that can be repeated.

| # | Task | Check | Status |
| --- | --- | --- | --- |
| 1 | Audit the repository, deployment and live URLs | Findings recorded below | Done |
| 2 | Keep every published article URL working | Each old URL has a page or a redirect | Done |
| 3 | Design system: one theme file, self-hosted fonts | No external font requests; all pages share `theme/site.scss` | Done |
| 4 | Navigation, footer and site metadata | Every page reaches Contact in one click | Done |
| 5 | Home | Who, what and how to make contact are in the first screen | Done |
| 6 | Services | Four services, each with problem, work and result | Done |
| 7 | Selected work | Every claim is supported by the project's repository | Done |
| 8 | About | No employer, client or result is stated without a source | Done |
| 9 | Contact form, confirmation page and email fallback | Netlify attributes are present in the rendered HTML | Done |
| 10 | Insights listing and article styling | Article text is unchanged; frozen results are reused | Done |
| 11 | SEO: titles, descriptions, canonical URLs, social image, 404 | Present in the rendered HTML | Done |
| 12 | Validate links, accessibility basics and responsive layouts | Link check passes; no horizontal scroll at 390 px | Done |
| 13 | Redesign: Inter, neutral surfaces, bordered cards, one accent | Values are in `DESIGN.md`; text contrast is at least 4.5:1 | Done |
| 14 | Simplify the layout and respond to visitor actions | Hover, services menu, example answer and form topic work in a browser test | Done |

## Needs the owner

| # | Task | Why |
| --- | --- | --- |
| A | Turn on form detection and email notifications in Netlify, then send a test enquiry from the deploy preview | These are account settings, and delivery cannot be tested locally |
| B | Review the wording on About and the engagement steps on Services | They describe how you work and your background |
| C | Restore bikepackscout.fyi, then link it from Selected work | It returned a server error on 1 January 2027 |
| D | Add a professional portrait to About | The repository only has an illustration |
| E | Finish and publish the Madrid appointments article | It is an unfinished, uncommitted draft and is not part of this change |
| F | Check the Plausible `data-domain` value | It includes `https://`; Plausible normally expects the bare domain |

## Audit findings

- Netlify serves the committed `_site` folder from `main`. Nothing is built on Netlify, so `_site` must be rendered and committed.
- Articles use `freeze: true`. Rendering reuses `_freeze` and runs no R or Python.
- `_site` contained five article folders with no source. Four were earlier versions of current articles and one was a one-sentence stub. `_redirects` now covers them.
- The old theme file name began with a space, so `_quarto.yml` did not match it.
- The email link on About pointed to a page that does not exist.
