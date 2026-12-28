/* 게시판 이동(#slug)에 맞춰 사이드바 강조와 글 목록을 갱신하고, 로그인한 관리자에게만 관리 링크를 보여 준다. */
(function () {
  function update() {
    var slug = decodeURIComponent(location.hash.slice(1));
    var onBoard = document.getElementById('post-list');
    if (!onBoard) return;
    var current = null;
    document.querySelectorAll('.nav-item[data-category]').forEach(function (a) {
      a.classList.remove('active');
      if (a.dataset.category === slug) current = a;
    });
    if (current) {
      current.classList.add('active');
      document.querySelectorAll('.nav-item[data-category]').forEach(function (a) {
        if (a.dataset.category === current.dataset.parent) a.classList.add('active');
      });
    }
    var shown = 0;
    onBoard.querySelectorAll('.post-list-item').forEach(function (li) {
      li.hidden = !!slug && li.dataset.category.split(' ').indexOf(slug) < 0;
      if (!li.hidden) shown++;
    });
    document.getElementById('board-title').textContent = current ? current.querySelector('.name').textContent : slug || 'Categories';
    document.getElementById('board-empty').hidden = shown > 0;
    document.getElementById('board-write').href = '/admin/#new' + (current ? '=' + slug : '');
  }
  function signedIn() {
    try { return !!sessionStorage.getItem('blog-admin-token'); } catch (e) { return false; }
  }
  if (signedIn()) document.querySelectorAll('[data-admin]').forEach(function (el) { el.hidden = false; });
  window.addEventListener('hashchange', update);
  update();
})();
