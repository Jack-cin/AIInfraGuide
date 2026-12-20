// 目的：定义 Astro 内容集合（guides / posts / interview）的数据来源与 frontmatter（Markdown 开头 --- 之间的元数据区） schema（规定字段名和类型的校验规则），
//       Astro 构建时据此校验每篇 Markdown 的元数据，字段不合法会让构建报错。
// 预期结果：`getCollection('guides' | 'posts' | 'interview')` 返回带类型与默认值的条目集合。
import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// guides 集合：学习指南/课程正文，存放于 docs/guides/**/*.md。
const guides = defineCollection({
  // glob loader（按通配符批量扫描文件的加载器）扫描 base 目录下所有 Markdown 文件作为集合条目。
  loader: glob({ pattern: '**/*.md', base: './docs/guides' }),
  schema: z.object({
    title: z.string(), // 文章标题
    description: z.string(), // 摘要，用于列表卡片与 SEO（搜索引擎优化，让页面更容易被搜到）
    pubDate: z.coerce.date(), // 发布日期（字符串会被强制转换为 Date）
    updatedDate: z.coerce.date().optional(), // 可选更新日期
    // 所属大类 slug（URL 里用的短英文标识），必须是预设枚举（enum，只能从固定的几个值里选）之一（与 src/utils/categories.ts 的键保持对应）
    category: z.enum([
      'learning-path',
      'prerequisites',
      'cuda-optimization',
      'distributed-training',
      'inference-optimization',
      'performance-analysis',
      'course',
    ]),
    order: z.number().default(0), // 同分类内排序权重，越小越靠前
    chapter: z.number().optional(), // 所属章节号，供 chapterGrouping 归组到「第N章」
    tags: z.array(z.string()).default([]), // 标签列表
    draft: z.boolean().default(false), // 草稿标记，true 时不对外展示
  }),
});

// posts 集合：博客文章，存放于 docs/posts/**/*.md。
const posts = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './docs/posts' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.coerce.date(),
    updatedDate: z.coerce.date().optional(),
    heroImage: z.string().optional(), // 可选封面图路径
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
    ref: z.string().optional(), // 可选外部引用/来源链接标识
  }),
});

// interview 集合：面试经验文章，存放于 docs/interview/**/*.md（由 scripts/convert-interview.mjs 生成）。
const interview = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './docs/interview' }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    pubDate: z.coerce.date(),
    company: z.string(), // 公司名（已归一化，如「字节跳动」「综合」）
    tier: z.enum(['T0', 'T1', 'T2', 'T3', 'T4', 'T5', '综合']), // 公司梯队
    interviewType: z.enum(['实习', '校招', '社招', '未知']).default('未知'), // 面试类型
    round: z.string().optional(), // 面试轮次，如「一面」「一二面」
    order: z.number().default(0), // 全局排序号 = 梯队基数 + 层内序号
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
  }),
});

// 导出所有集合供 Astro 识别注册。
export const collections = { guides, posts, interview };
