# Design system

All values live in `theme/site.scss`. Change tokens there, not in pages. The structure takes its cues from aishippinglabs.com; the colours are this site's own.

## Principles

1. **Neutral page, one accent.** Green marks actions, links and a single highlighted phrase.
2. **Space before boxes.** White space separates content. Only things you can click look like cards.
3. **One typeface.** Size and weight carry the hierarchy.
4. **Respond, don't perform.** Motion answers a hover, press, selection or page change, in under 0.2 seconds. Nothing animates on its own or because the visitor scrolled. Visitors who ask for reduced motion get none.

## Colour

| Token | Value | Use | Contrast on white |
| --- | --- | --- | --- |
| `$ink` | #18332E | Headings, button hover | 13.5:1 |
| `$text` | #1D2B28 | Body text | 14.7:1 |
| `$muted` | #52635E | Secondary text | 6.4:1 |
| `$accent` | #1F6B58 | Buttons, links, highlighted phrase | 6.4:1 |
| `$sage` | #C8DED5 | Icon chips only | Not for text |
| `$tint` | #EAF3EF | Tags, current item in the services menu | Not for text |
| `$surface` | #F8FAF9 | Home example, closing call to action, footer | Not for text |
| `$line` | #DFE6E3 | Borders | Not for text |

## Type

Inter, self-hosted. Headings use weight 600 with tight spacing, labels 500 and text 400.

| Role | Size |
| --- | --- |
| Home headline | 40 to 68 px |
| Page title | 36 to 56 px |
| Section heading | 28 to 36 px |
| Card heading | 18 px |
| Body | 16 px |

## Layout

Content is at most 74rem wide. Sections have 48 to 96 px of vertical space. Use `section-alt` sparingly, to single out one section. Cards have 8 px corners; buttons and fields have 6 px.

## Components

| Class | Use |
| --- | --- |
| `hero`, `promises` | Opening of the home page and its three short commitments |
| `page-head`, `intro` | Page title; section introduction |
| `button`, `button-outline` | One main action per group; outline for the alternative |
| `grid-2`, `grid-3`, `grid-4` | Card layouts, one column on phones |
| `tile` | Card, always a link: `<a class="tile">` |
| `point`, `step` | Text column that is not a link; step number |
| `go`, `more` | Arrow that moves on hover; text link with an arrow |
| `jump` | Sticky menu that marks the section being read |
| `record` | Example answer with expandable rows |
| `question`, `answer` | In a record: the question asked and its headline figure |
| `chip` | Icon at the top of a card |
| `pill`, `tag` | Audience line in the hero; project status |
| `split`, `facts` | Heading beside detail; label and description pairs |
| `cta` | Closing call to action |
| `enquiry`, `choices` | Contact form; selectable topics |

Icons are Bootstrap Icons, which Quarto already includes. Mark them `aria-hidden="true"`.

Behaviour is in `assets/site.js`. Every page must still work without it.
