# Design system

All values live in `theme/site.scss`. Change tokens there, not in pages. The structure takes its cues from aishippinglabs.com; the colours are this site's own.

## Principles

1. **Neutral page, one accent.** Green marks actions, links and a single highlighted phrase.
2. **Borders, not shadows.** Hairlines and off-white surfaces separate content.
3. **One typeface.** Size and weight carry the hierarchy.

## Colour

| Token | Value | Use | Contrast on white |
| --- | --- | --- | --- |
| `$ink` | #18332E | Headings, button hover | 13.5:1 |
| `$text` | #1D2B28 | Body text | 14.7:1 |
| `$muted` | #52635E | Secondary text | 6.4:1 |
| `$accent` | #1F6B58 | Buttons, links, highlighted phrase | 6.4:1 |
| `$sage` | #C8DED5 | Icon chips only | Not for text |
| `$tint` | #EAF3EF | Tags, top of page headers | Not for text |
| `$surface` | #F8FAF9 | Alternate sections, cards on white | Not for text |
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

Content is at most 74rem wide. Sections have 56 to 112 px of vertical space and alternate between `section` and `section section-alt`. Cards have 8 px corners; buttons and fields have 6 px.

## Components

| Class | Use |
| --- | --- |
| `hero`, `promises` | Opening of the home page and its three short commitments |
| `page-head`, `intro` | Page title; section introduction |
| `button`, `button-outline` | One main action per group; outline for the alternative |
| `grid-2`, `grid-3`, `grid-4` | Card layouts, one column on phones |
| `tile` | Card. Use `<a class="tile">` only when the whole card is a link |
| `chip` | Icon or step number at the top of a card |
| `pill`, `tag` | Audience line in the hero; project status |
| `split`, `facts` | Heading beside detail; label and description pairs |
| `question`, `answer` | Example card: the question asked and its headline figure |
| `cta` | Closing call to action |
| `enquiry` | Contact form |

Icons are Bootstrap Icons, which Quarto already includes. Mark them `aria-hidden="true"`.
