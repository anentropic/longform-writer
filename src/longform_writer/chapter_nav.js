// The Story tab's chapter links (ui._chapter_nav): scroll to the chapter's heading, found by
// its text, since Gradio doesn't give markdown headings stable ids
document.addEventListener("click", (event) => {
  const link = event.target.closest(".chapter-nav a[data-chapter]");
  const story = document.getElementById("story-view");
  if (!link || !story) return;
  event.preventDefault();
  const wanted = link.dataset.chapter;
  const chapters = [...story.querySelectorAll("h2")].filter((h) =>
    /^Chapter\s/.test(h.textContent.trim()),
  );
  const target =
    wanted === "top"
      ? story
      : (chapters.find((h) => h.textContent.trim().startsWith(`Chapter ${wanted}`)) ??
        chapters[Number(wanted) - 1]);
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  target?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
});
