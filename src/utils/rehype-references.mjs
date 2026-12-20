// 目的：rehype 插件（在 HTML 语法树上做批量改写的插件）——把「参考资料」标题（h2，二级标题）到下一个 h2 之间的所有节点包进
//       <section class="references">，以便用更小、更淡的样式渲染参考文献列表而不影响正文其他部分。
// 预期结果：AST（把文档表示成树形结构的数据，节点就是元素和文本）中「参考资料」h2 之后、下一个 h2 之前的兄弟节点都成为 section.references 的子节点；
//           没有「参考资料」h2 的文档结构保持不变。
// Wrap everything between a "参考资料" <h2> and the next <h2> in
// <section class="references"> so the reference list can use a smaller,
// muted style without touching the rest of the article.

// 递归拼接节点树中的所有文本内容（用于判断 h2 标题文字是否包含「参考资料」）。
const textOf = (node) =>
  node.type === 'text' ? node.value : (node.children ?? []).map(textOf).join('');

// 判断节点是否为 <h2> 元素。
const isH2 = (node) => node.type === 'element' && node.tagName === 'h2';

// 返回 rehype 转换器：遍历根节点的子节点，遇到「参考资料」h2 时开启收集区间。
export default function rehypeReferences() {
  return (tree) => {
    const out = [];
    // 当前正在收集的 references section；null 表示未处于参考资料区间。
    let section = null;
    for (const child of tree.children) {
      if (isH2(child)) {
        // 遇到任意 h2 都结束上一个参考资料区间。
        section = null;
        out.push(child);
        // 若该 h2 文本含「参考资料」，新建 section 并立即压入输出，后续兄弟节点会被收进其中。
        if (textOf(child).includes('参考资料')) {
          section = {
            type: 'element',
            tagName: 'section',
            properties: { className: ['references'] },
            children: [],
          };
          out.push(section);
        }
        continue;
      }
      // 区间内节点收进 section，区间外节点保持原位置输出。
      if (section) section.children.push(child);
      else out.push(child);
    }
    // 用重组后的子节点列表替换原 AST 子节点。
    tree.children = out;
  };
}
