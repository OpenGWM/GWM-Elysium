export const $ = id => document.getElementById(id);

export function setToast(msg) { $("statusToast").textContent = msg; }

export function flashStage() {
  const f = $("stageFlash");
  f.classList.remove("pop");
  void f.offsetWidth;
  f.classList.add("pop");
  setTimeout(() => f.classList.remove("pop"), 380);
}

export function setLoader(show, txt) {
  if (txt) $("loaderTxt").textContent = txt;
  $("stageLoader").classList.toggle("show", !!show);
}
