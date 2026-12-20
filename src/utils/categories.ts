// 目的：指南分类字典——集中维护 6 个学习大类的 slug（URL 里用的英文短标识）、中文标签、图标与展示顺序，
//       供侧边栏、首页卡片和类型约束共用，避免各处散落硬编码（把值直接写死在代码里）。
// 预期结果：GUIDE_CATEGORIES 的键集合即 CategorySlug 联合类型（只能是这几个值之一的类型，'learning-path' | ...），
//           order 决定各分类在页面上的排列先后。
export const GUIDE_CATEGORIES = {
  'learning-path': { label: 'AIInfra学习路线', icon: '🗺️', order: 1 },
  'prerequisites': { label: 'AIInfra前置基础', icon: '📚', order: 2 },
  'cuda-optimization': { label: 'CUDA编程与算子优化', icon: '⚡', order: 3 },
  'distributed-training': { label: '分布式训练', icon: '🌐', order: 4 },
  'inference-optimization': { label: '推理优化', icon: '🚀', order: 5 },
  'performance-analysis': { label: '性能分析', icon: '📊', order: 6 },
} as const;

// 从字典键推导出的分类 slug 联合类型，用于 category 参数/字段的类型安全约束。
export type CategorySlug = keyof typeof GUIDE_CATEGORIES;
