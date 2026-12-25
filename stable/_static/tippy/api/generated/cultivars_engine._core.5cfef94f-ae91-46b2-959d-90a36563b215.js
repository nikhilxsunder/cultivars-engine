selector_to_html = {"a[href=\"#modules\"]": "<h2 class=\"tippy-header\" style=\"margin-top: 0;\">Modules<a class=\"headerlink\" href=\"#modules\" title=\"Link to this heading\">#</a></h2>", "a[href=\"#module-cultivars_engine._core\"]": "<h1 class=\"tippy-header\" style=\"margin-top: 0;\">cultivars_engine._core<a class=\"headerlink\" href=\"#module-cultivars_engine._core\" title=\"Link to this heading\">#</a></h1><p>Primitive layer: constants, value objects, contracts, and pure functions.</p><p>Nothing in this subpackage knows what a model is. Every symbol here has more\nthan one consumer \u2013 that is the test for belonging in <code class=\"docutils literal notranslate\"><span class=\"pre\">_core</span></code> rather than\nin <code class=\"docutils literal notranslate\"><span class=\"pre\">_internals</span></code>, which houses mono-consumer mechanism plumbing.</p>"}
skip_classes = ["headerlink", "sd-stretched-link"]

window.onload = function () {
    for (const [select, tip_html] of Object.entries(selector_to_html)) {
        const links = document.querySelectorAll(`article.bd-article ${select}`);
        for (const link of links) {
            if (skip_classes.some(c => link.classList.contains(c))) {
                continue;
            }
            link.classList.add('has-tippy');
            tippy(link, {
                content: tip_html,
                allowHTML: true,
                arrow: true,
                placement: 'auto-start', maxWidth: 500, interactive: true, theme: 'material', delay: [200, 0],
                onShow(instance) {MathJax.typesetPromise([instance.popper]).then(() => {});},
            });
        };
    };
    console.log("tippy tips loaded!");
};
