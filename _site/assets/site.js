// Small enhancements. Every page works without this file.
(() => {
  // Header line appears once the page has moved
  const header = document.querySelector("#quarto-header");
  const onScroll = () => header && header.classList.toggle("is-scrolled", window.scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Services menu marks the section being read
  const links = [...document.querySelectorAll(".jump a")];
  if (links.length) {
    const sections = links.map((a) => document.getElementById(a.hash.slice(1)));
    const menu = links[0].parentElement;
    let shown = -1;
    const mark = () => {
      let current = 0;
      sections.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.4) current = i; });
      if (current === shown) return;
      shown = current;
      links.forEach((a, i) => i === current ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
      menu.scrollLeft = links[current].offsetLeft - 20; // keep it visible on phones
    };
    addEventListener("scroll", mark, { passive: true });
    addEventListener("resize", mark);
    mark();
  }

  // Contact form: select the service the visitor came from, and show that it is sending
  const form = document.querySelector("form.enquiry");
  if (form) {
    const topic = new URLSearchParams(location.search).get("topic");
    const option = [...form.querySelectorAll("[name=topic]")].find((o) => o.dataset.topic === topic);
    if (option) option.checked = true;
    const button = form.querySelector("button");
    const label = button.textContent;
    form.addEventListener("submit", () => { button.disabled = true; button.textContent = "Sending…"; });
    addEventListener("pageshow", () => { button.disabled = false; button.textContent = label; });
  }
})();
