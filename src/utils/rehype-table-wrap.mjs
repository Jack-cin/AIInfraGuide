// 目的：rehype 插件——把 Markdown 中每个 <table> 包进 <div class="table-wrap">，
//       让宽表格在自身容器内横向滚动，而不是把移动端整页撑宽。
// 预期结果：输出的 HTML 表格结构为 <div class="table-wrap" tabindex="0" role="region" aria-label="表格"><table>…</table></div>。
export default function rehypeTableWrap() {
  // 递归遍历 hast 节点树：对每个节点的子节点映射并替换其中的 table。
  const walk = (node) => {
    // 文本/注释等叶子节点没有 children，直接返回。
    if (!node.children) return;
    node.children = node.children.map((child) => {
      if (child.type === 'element' && child.tagName === 'table') {
        // 用包裹 div 替换原 table：tabIndex=0 让键盘可聚焦并滚动，role=region + aria-label 提升无障碍语义。
        return {
          type: 'element',
          tagName: 'div',
          properties: { className: ['table-wrap'], tabIndex: 0, role: 'region', ariaLabel: '表格' },
          children: [child],
        };
      }
      // 非 table 节点继续向下递归查找嵌套表格。
      walk(child);
      return child;
    });
  };
  // 返回 rehype 转换器：接收整棵 AST，原地修改 tree.children。
  return (tree) => walk(tree);
}
