// The Library tab's reader (reader.py), run by its gr.HTML as `js_on_load`: a link asks the
// server for the page it names, which replaces this one
element.addEventListener("click", async (event) => {
  const link = event.target.closest("a[data-nav]");
  if (!link) return;
  event.preventDefault();
  props.value = await server.reader_page(link.dataset.nav);
  // a new page starts at its top
  if (element.getBoundingClientRect().top < 0) element.scrollIntoView({ block: "start" });
});
