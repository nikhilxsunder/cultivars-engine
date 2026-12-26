selector_to_html = {"a[href=\"#module-cultivars_engine._core\"]": "<h1 class=\"tippy-header\" style=\"margin-top: 0;\">cultivars_engine._core<a class=\"headerlink\" href=\"#module-cultivars_engine._core\" title=\"Link to this heading\">#</a></h1><p>Primitive layer: constants, value records, contracts and pure functions.</p><p>Nothing in this subpackage knows what a model is. Its functions take\narrays and plain values and return arrays, tuples and small records;\nthe models, the results and the estimation mechanisms that call them\nlive in <a class=\"reference internal\" href=\"cultivars_engine._internals.html#module-cultivars_engine._internals\" title=\"cultivars_engine._internals\"><code class=\"xref py py-mod docutils literal notranslate\"><span class=\"pre\">cultivars_engine._internals</span></code></a>, and the public classes in\n<code class=\"docutils literal notranslate\"><span class=\"pre\">cultivars</span></code>.</p>", "a[href=\"#modules\"]": "<h2 class=\"tippy-header\" style=\"margin-top: 0;\">Modules<a class=\"headerlink\" href=\"#modules\" title=\"Link to this heading\">#</a></h2>"}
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
