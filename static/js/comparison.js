const table = document.getElementById("compare-table");
if (table) {
  const body = table.querySelector("tbody");
  const headers = table.querySelectorAll("th[data-sort]");
  let direction = 1;

  headers.forEach((header) => {
    header.addEventListener("click", () => {
      const key = header.dataset.sort;
      const rows = [...body.querySelectorAll("tr[data-sortable]")];
      rows.sort((left, right) => {
        const a = left.getAttribute(`data-${key}`) ?? "";
        const b = right.getAttribute(`data-${key}`) ?? "";
        const numeric = Number.parseFloat(a);
        const other = Number.parseFloat(b);
        if (Number.isFinite(numeric) && Number.isFinite(other)) {
          return (numeric - other) * direction;
        }
        return a.localeCompare(b) * direction;
      });
      body.replaceChildren(...rows);
      direction *= -1;
    });
  });
}
