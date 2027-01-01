-- Adds <link rel="canonical"> so /about and /about.html count as one page.
local SITE = "https://edugonalmo.netlify.app/"

function Meta(meta)
  if not quarto.doc.is_format("html") then return end
  local root = quarto.project.directory
  local input = quarto.doc.input_file
  if not root or input:sub(1, #root) ~= root then return end
  local path = input:sub(#root + 2):gsub("%.qmd$", ".html"):gsub("index%.html$", "")
  if path == "404.html" then return end
  quarto.doc.include_text("in-header", '<link rel="canonical" href="' .. SITE .. path .. '">')
end
