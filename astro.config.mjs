// 目的：Astro（把 Markdown 文档构建成静态网站的框架）站点全局配置——声明站点地址与子路径、集成插件、Markdown 代码高亮与内容转换管线。
// 预期结果：`astro build/dev` 以 /AIInfraGuide 为 base 输出站点；Markdown 中的公式、标题锚点、
//           外链、表格包裹、参考资料区块和代码块高亮均按此处配置处理。
import { defineConfig } from 'astro/config';
import tailwind from '@astrojs/tailwind';
import sitemap from '@astrojs/sitemap';
import rehypeSlug from 'rehype-slug';
import rehypeAutolinkHeadings from 'rehype-autolink-headings';
import rehypeExternalLinks from 'rehype-external-links';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeTableWrap from './src/utils/rehype-table-wrap.mjs';
import rehypeReferences from './src/utils/rehype-references.mjs';

export default defineConfig({
  // 站点域名（GitHub Pages 用户名站点——GitHub 提供的免费静态网站托管）；与 base 拼出完整公开 URL。
  site: 'https://caomaolufei.github.io',
  // 项目部署在子路径 /AIInfraGuide 下，所有资源与链接都会带上该前缀。
  base: '/AIInfraGuide',
  // 集成：Tailwind CSS（用短类名直接写样式的 CSS 框架）样式管线 + 自动生成 sitemap.xml（站点地图，告诉搜索引擎有哪些页面）利于搜索引擎收录。
  integrations: [tailwind(), sitemap()],
  experimental: {
    // 启用新版 Content Layer API（统一读取和缓存 Markdown 等内容数据的新接口，配合 src/content/config.ts 中的 glob loader 按文件批量加载）。
    contentLayer: true,
  },
  markdown: {
    shikiConfig: {
      // 把 ```cuda 代码块按 cpp 语法高亮（CUDA 与 C++ 基本同构）。
      langAlias: { cuda: 'cpp' },
      // 同时生成亮/暗两套主题，暗色通过 CSS 变量 --shiki-dark 切换（见 global.css）。
      themes: {
        light: 'github-light',
        dark: 'github-dark',
      },
      // 默认输出亮色内联样式；base 颜色走 light 主题。
      defaultColor: 'light',
      // 不自动折行，长代码行由容器横向滚动。
      wrap: false,
    },
    // remark 阶段（解析 Markdown 文本的一步）：解析 $...$ / $$...$$ 数学语法，交给后续 rehype-katex（把公式转成网页数学排版的插件）渲染。
    remarkPlugins: [remarkMath],
    // rehype 阶段（拿到 HTML 后按顺序执行的一串加工步骤）：
    rehypePlugins: [
      // 1) 为每个标题生成 id（slug——网址里用的短标识），供目录锚点跳转。
      rehypeSlug,
      // 2) 用 <a href="#id"> 包裹标题文本，实现点击标题即跳转/复制锚点。
      [rehypeAutolinkHeadings, { behavior: 'wrap' }],
      // 3) 站外链接在新标签页打开，并附加 nofollow/opener 安全属性。
      [rehypeExternalLinks, { target: '_blank', rel: ['nofollow', 'noopener'] }],
      // 4) 把数学公式 HTML 输出为 KaTeX 结构。
      rehypeKatex,
      // 5) 自定义：给 <table> 包一层可横向滚动的 .table-wrap。
      rehypeTableWrap,
      // 6) 自定义：把「参考资料」标题到下个 h2 之间的内容包进 .references。
      rehypeReferences,
    ],
  },
});
