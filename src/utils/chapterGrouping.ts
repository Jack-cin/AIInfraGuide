// 目的：章节分组工具——把扁平的（没有层级的平铺）guides 文章列表组织成「章节标题 → 子文章」两级结构，
//       或展开为阅读顺序，供侧边栏目录与上一章/下一章导航使用。
// 预期结果：groupByChapter 返回 { chapters: [{ chapter, children }], ungrouped }；
//           flattenChapterOrder 返回按「未分组 → 第1章 → 第1章子文 → 第2章 → …」排列的文章数组。
import type { CollectionEntry } from 'astro:content';

// guides 集合（Astro 的内容集合，相当于一类文章的目录）条目的类型别名，便于下方函数签名复用。
type Guide = CollectionEntry<'guides'>;

// 一个章节分组：章节入口文章（标题形如「第N章 …」）+ 挂在该章下的子文章列表。
export interface ChapterGroup {
  /** The chapter entry itself (第N章 file) */
  chapter: Guide;
  /** Child articles belonging to this chapter */
  children: Guide[];
}

// 分组结果：有序章节组列表，以及没能归入任何章节的文章。
export interface GroupedResult {
  chapters: ChapterGroup[];
  /** Articles that don't belong to any chapter */
  ungrouped: Guide[];
}

/** Regex to detect chapter files by title: "第N章" */
// 标题以「第N章」开头的文章视为章节入口；捕获组 1（正则里用括号圈出、能单独取出的那一小段）是章节数字。
const CHAPTER_TITLE_RE = /^第(\d+)章/;

/** Check if an item is a chapter file (by title) */
// 判断文章是否为章节入口文章（标题匹配「第N章」）。
function isChapterItem(item: Guide): boolean {
  return CHAPTER_TITLE_RE.test(item.data.title);
}

/** Extract chapter number from title */
// 从标题中解析章节号；不匹配时返回 0（理论上不会走到，因为调用前已过滤）。
function getChapterNumber(item: Guide): number {
  const m = item.data.title.match(CHAPTER_TITLE_RE);
  return m ? parseInt(m[1], 10) : 0;
}

/**
 * Group a flat list of articles into chapter groups.
 * - Chapter files (title matches "第N章") become group headers.
 * - Articles with a `chapter` field are nested under the matching chapter.
 * - Articles without a `chapter` field and non-chapter files go to `ungrouped`.
 */
// 输入：任意顺序的 guides 条目数组；输出：按章节号排序的章节组 + 未归组文章。
export function groupByChapter(items: Guide[]): GroupedResult {
  // 先按 frontmatter.order 升序排序（frontmatter 是文章头部记录标题、顺序等信息的元数据区；复制后排序，不修改入参），保证章内子文章顺序稳定。
  const sorted = [...items].sort((a, b) => a.data.order - b.data.order);

  // Separate chapter entries and regular articles
  // 拆分为「章节入口」与「普通文章」两类。
  const chapterEntries = sorted.filter(isChapterItem);
  const regularArticles = sorted.filter((item) => !isChapterItem(item));

  // Build a map: chapterNumber -> ChapterGroup
  // 建立 章节号 → 分组 的映射，初始 children 为空数组。
  const chapterMap = new Map<number, ChapterGroup>();
  for (const ch of chapterEntries) {
    const num = getChapterNumber(ch);
    chapterMap.set(num, { chapter: ch, children: [] });
  }

  const ungrouped: Guide[] = [];

  // 遍历普通文章：若 frontmatter.chapter 指向已存在的章节号则挂到该章下，否则放入未分组。
  for (const article of regularArticles) {
    const chNum = article.data.chapter;
    if (chNum !== undefined && chapterMap.has(chNum)) {
      chapterMap.get(chNum)!.children.push(article);
    } else {
      ungrouped.push(article);
    }
  }

  // Sort chapters by their chapter number
  // 章节组按章节数字升序输出（而非插入顺序），确保目录顺序正确。
  const chapters = [...chapterMap.values()].sort(
    (a, b) => getChapterNumber(a.chapter) - getChapterNumber(b.chapter)
  );

  return { chapters, ungrouped };
}

/**
 * Flatten chapter groups into reading order:
 * ungrouped first, then chapter1 → children → chapter2 → children → ...
 */
// 输入：guides 条目数组；输出：线性阅读顺序数组（未分组在前，随后每章入口紧跟其子文章）。
export function flattenChapterOrder(items: Guide[]): Guide[] {
  const { chapters, ungrouped } = groupByChapter(items);
  const result: Guide[] = [...ungrouped];
  for (const group of chapters) {
    // 先放章节入口文章，再展开其全部子文章。
    result.push(group.chapter);
    result.push(...group.children);
  }
  return result;
}
