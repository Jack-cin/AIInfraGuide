// 目的：面试经验分组工具——把 interview 文章按「梯队（按公司档次分的 T0–T5 组） tier → 公司 company」两级聚合，
//       并提供扁平化阅读顺序，供面经列表页按梯队分区展示。
// 预期结果：groupByCompany 返回按 T0→…→综合 排序的 TierGroup 数组，每组内公司按文章数降序；
//           flattenCompanyOrder 返回按 order 字段升序的线性列表。
import type { CollectionEntry } from 'astro:content';

// interview 集合条目的类型别名。
type Interview = CollectionEntry<'interview'>;

// 单个公司的文章分组。
export interface CompanyGroup {
  company: string;
  articles: Interview[];
}

// 单个梯队的展示分组：梯队标识、中文标签、主题色 + 下属公司分组。
export interface TierGroup {
  tier: string;
  label: string;
  color: string;
  companies: CompanyGroup[];
}

// 梯队元数据字典：每个 tier 的展示名与主题色（用于徽章/标题着色）。
export const TIER_META: Record<string, { label: string; color: string }> = {
  T0: { label: 'T0 大厂', color: '#EF4444' },
  T1: { label: 'T1 大厂/独角兽', color: '#F59E0B' },
  T2: { label: 'T2 AI 独角兽', color: '#8B5CF6' },
  T3: { label: 'T3 芯片/硬件', color: '#06B6D4' },
  T4: { label: 'T4 车企/自驾', color: '#10B981' },
  T5: { label: 'T5 其他', color: '#6B7280' },
  综合: { label: '综合面经', color: '#3B82F6' },
};

// 梯队的固定展示顺序（综合面经排在最后）。
const TIER_ORDER = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', '综合'];

/**
 * Group interview entries by tier → company.
 * Returns an array of TierGroup sorted by tier order,
 * each containing CompanyGroups sorted by article count descending.
 */
// 输入：interview 条目数组（任意顺序）；输出：两级分组结果，内部文章保持 order 升序。
export function groupByCompany(items: Interview[]): TierGroup[] {
  // 先按 frontmatter.order 升序排序（frontmatter 是文章头部记录梯队、公司、顺序等信息的元数据区；复制数组，不改入参），决定组内文章顺序。
  const sorted = [...items].sort((a, b) => a.data.order - b.data.order);

  // tier → company → articles
  // 两层 Map：外层键为梯队，内层键为公司，值为该公司文章列表。
  const tierMap = new Map<string, Map<string, Interview[]>>();

  for (const item of sorted) {
    const tier = item.data.tier;
    const company = item.data.company;
    // 不存在则逐层初始化，再把文章追加到对应公司数组末尾。
    if (!tierMap.has(tier)) tierMap.set(tier, new Map());
    const companyMap = tierMap.get(tier)!;
    if (!companyMap.has(company)) companyMap.set(company, []);
    companyMap.get(company)!.push(item);
  }

  const result: TierGroup[] = [];

  // 按 TIER_ORDER 固定顺序输出，数据中没有的梯队直接跳过。
  for (const tier of TIER_ORDER) {
    const companyMap = tierMap.get(tier);
    if (!companyMap) continue;

    // 查元数据；未知梯队用灰色兜底并直接用原始 tier 作为标签。
    const meta = TIER_META[tier] ?? { label: tier, color: '#6B7280' };
    // 把 Map 条目转成 CompanyGroup 数组，按文章数量降序（文章多的公司排前面）。
    const companies: CompanyGroup[] = [...companyMap.entries()]
      .map(([company, articles]) => ({ company, articles }))
      .sort((a, b) => b.articles.length - a.articles.length);

    result.push({ tier, ...meta, companies });
  }

  return result;
}

/**
 * Flatten all interviews into reading order: sorted by tier order, then by `order` field.
 */
// 输入：interview 条目数组；输出：按 order 升序的新数组（order 已内含梯队基数，故天然按梯队分组）。
export function flattenCompanyOrder(items: Interview[]): Interview[] {
  return [...items].sort((a, b) => a.data.order - b.data.order);
}
