#!/usr/bin/env node
// 目的：节点工具脚本——批量把 Hexo（博客框架）格式的面试经验 Markdown（含 YAML frontmatter，即开头 --- 之间的元数据块）
//       转换成 Astro 内容集合（Astro 统一管理 Markdown 内容的方式）格式（docs/interview/*.md），并自动推导公司、层级、面试类型、
//       面试轮次、排序号与描述等结构化字段。
// 预期结果：在 docs/interview 下生成与源文件一一对应的 .md（文件名中的下划线换成连字符），
//           frontmatter 满足 src/content/config.ts 中 interview schema（规定字段名和类型的结构定义）；控制台打印转换数量与各层级统计。
/**
 * Hexo → Astro interview post converter
 * Reads 182 Hexo-format .md files and converts them to Astro content collection format.
 */

import fs from 'node:fs';
import path from 'node:path';

// ─── Configuration ───────────────────────────────────────────────────────────

// 源目录：同仓库上级的 Hexo 博客 _posts/面试宝典/.../AIInfra面经 目录
// （import.meta.dirname 是 scripts/ 目录，.. 回到项目根，再进兄弟仓库）。
const SOURCE_DIR = path.resolve(
  import.meta.dirname,
  '../../zhengshengning.github.io/source/_posts/面试宝典/AI Infra/AIInfra面经',
);
// 输出目录：项目的 docs/interview，由 Astro interview 内容集合通过 glob loader（按通配符批量读取文件的加载器）读取。
const OUTPUT_DIR = path.resolve(import.meta.dirname, '../docs/interview');

// Sub-departments that fold into the parent company
// 子公司/事业部名 → 母公司名的归一化映射：把「字节跳动_抖音」这类文件名前缀折叠到母公司，便于分组统计。
const SUB_DEPT_MAP = {
  // 字节跳动
  字节跳动_AML: '字节跳动',
  字节跳动_抖音: '字节跳动',
  字节跳动_抖音电商: '字节跳动',
  字节跳动_豆包: '字节跳动',
  // 阿里巴巴
  阿里巴巴_云: '阿里巴巴',
  阿里巴巴_淘天: '阿里巴巴',
  阿里巴巴_国际: '阿里巴巴',
  阿里巴巴_控股集团: '阿里巴巴',
  // 腾讯
  腾讯_TEG: '腾讯',
  // 美团
  美团_北斗: '美团',
  // 科大讯飞
  科大讯飞_飞星: '科大讯飞',
  // OPPO
  OPPO_云: 'OPPO',
  // 理想汽车
  理想汽车_云: '理想汽车',
};

// 公司 → 梯队的映射（T0 头部大厂 … T4 车企/自驾，综合为跨公司合集）；
// 未出现在表中的公司会回退为 'T5'。层级决定前端分组和排序。
const TIER_MAP = {
  字节跳动: 'T0',
  阿里巴巴: 'T0',
  腾讯: 'T0',
  百度: 'T0',
  快手: 'T1',
  美团: 'T1',
  蚂蚁: 'T1',
  京东: 'T1',
  华为: 'T1',
  OPPO: 'T1',
  小米: 'T1',
  拼多多: 'T1',
  B站: 'T1',
  MiniMax: 'T2',
  阶跃星辰: 'T2',
  智谱: 'T2',
  商汤: 'T2',
  旷视科技: 'T2',
  英伟达: 'T3',
  壁仞科技: 'T3',
  寒武纪: 'T3',
  摩尔线程: 'T3',
  飞腾: 'T3',
  沐曦: 'T3',
  三星: 'T3',
  太初: 'T3',
  遂原科技: 'T3',
  燧原科技: 'T3',
  北极雄芯: 'T3',
  后摩智能: 'T3',
  原粒半导体: 'T3',
  海光: 'T3',
  蔚来: 'T4',
  小鹏汽车: 'T4',
  理想汽车: 'T4',
  大疆车载: 'T4',
  卓驭: 'T4',
  文远知行: 'T4',
  元戎启行: 'T4',
  小马智行: 'T4',
  辉羲智能: 'T4',
  易控智驾: 'T4',
  综合: '综合',
};

// Tier order base for the `order` field (ensures T0 sorts before T1 etc.)
// 各层级 order 的起始基数：间隔 1000，使 T0 的所有文章 order 都小于 T1，依此类推；综合排最前。
const TIER_ORDER_BASE = {
  综合: 0,
  T0: 1000,
  T1: 2000,
  T2: 3000,
  T3: 4000,
  T4: 5000,
  T5: 6000,
};

// Tags to filter out (generic, non-technical)
// 需要剔除的泛化标签集合（所有文章都带、对筛选/展示没有区分度的标签）。
const GENERIC_TAGS = new Set([
  'AIInfra',
  'AI Infra',
  '面经',
  '大厂面经',
  '求职面试',
]);

// Special prefix patterns → company "综合"
// 文件名以这些前缀开头时不属于单一公司，归类为「综合」面经。
const ZONGHE_PREFIXES = [
  'AI_Infra_综合面经题库',
  'AI_Infra_面经',
  'AI_Infra_校招',
  'AI_Infra_一面',
];

// ─── Helpers ─────────────────────────────────────────────────────────────────

/**
 * 解析 Hexo 风格的 YAML frontmatter。
 * 输入：整篇 Markdown 原始字符串；输出：{ frontmatter: 字段对象, body: 正文 }。
 * 只支持简单 key: value 与行内数组 [a, b]，足以覆盖 Hexo 文章常用字段（title/tags/date）。
 */
function parseFrontmatter(raw) {
  // 匹配顶部 --- ... --- 区块；用 \r?\n 兼容 CRLF 换行。
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (!match) return { frontmatter: {}, body: raw };

  const fm = {};
  const fmRaw = match[1];
  // 正文从 frontmatter 结束位置之后开始。
  const body = raw.slice(match[0].length);

  // Parse simple YAML-like fields
  for (const line of fmRaw.split('\n')) {
    const kvMatch = line.match(/^(\w+):\s*(.*)$/);
    if (kvMatch) {
      const [, key, val] = kvMatch;
      // Handle inline array: [a, b, c]
      if (val.startsWith('[') && val.endsWith(']')) {
        // 去掉方括号后按逗号切分，并去除每项两侧引号与空白。
        fm[key] = val
          .slice(1, -1)
          .split(',')
          .map((s) => s.trim().replace(/^['"]|['"]$/g, ''));
      } else {
        // 标量值：去除首尾成对引号。
        fm[key] = val.replace(/^['"]|['"]$/g, '');
      }
    }
  }

  return { frontmatter: fm, body };
}

/**
 * 从文件名推断所属公司。
 * 规则优先级：综合前缀 → 小厂前缀 → 取 "_AI_Infra" 之前的前缀（再经 SUB_DEPT_MAP 折叠事业部）→ 回退「综合」。
 */
function extractCompany(filename) {
  const stem = filename.replace(/\.md$/, '');

  // Check "综合" special prefixes
  for (const prefix of ZONGHE_PREFIXES) {
    if (stem.startsWith(prefix)) return '综合';
  }

  // 小厂
  if (stem.startsWith('小厂_')) return '小厂';

  // Extract company: everything before _AI_Infra
  const aiIdx = stem.indexOf('_AI_Infra');
  if (aiIdx === -1) return '综合';

  const rawCompany = stem.slice(0, aiIdx);

  // Fold sub-departments
  if (SUB_DEPT_MAP[rawCompany]) return SUB_DEPT_MAP[rawCompany];

  return rawCompany;
}

/** 根据标题关键字判断面试类型：实习 / 校招 / 社招，都没有则返回「未知」。 */
function extractInterviewType(title) {
  if (title.includes('实习')) return '实习';
  if (title.includes('校招')) return '校招';
  if (title.includes('社招')) return '社招';
  return '未知';
}

/** 从标题中提取面试轮次（如「一面」「二面」「一二面」），匹配不到返回 undefined（该字段在 frontmatter 中省略）。 */
function extractRound(title) {
  // Match patterns like 一面, 二面, 三面, 一二面, 一二三面
  const m = title.match(/([一二三四五六七八九十]+面)/);
  return m ? m[1] : undefined;
}

/** 过滤泛化标签：非数组输入返回空数组，否则剔除 GENERIC_TAGS 中的标签，保留技术方向标签。 */
function filterTags(tags) {
  if (!Array.isArray(tags)) return [];
  return tags.filter((t) => !GENERIC_TAGS.has(t));
}

/** 清理正文：去掉 Hexo 的 <!-- more --> 摘要标记以及紧随其后的 --- 分隔线，并裁剪首尾空白。 */
function cleanBody(body) {
  // Remove <!-- more --> and the --- separator right after it
  return body
    .replace(/<!--\s*more\s*-->\s*\n*---\s*\n*/g, '')
    .replace(/<!--\s*more\s*-->\s*\n*/g, '')
    .trim();
}

/** 规范化日期：取 "YYYY-MM-DD HH:mm:ss" 的日期部分；缺省返回默认日期 2026-04-15。 */
function extractDate(dateStr) {
  if (!dateStr) return '2026-04-15';
  // Handle "2026-04-15 12:00:00" → "2026-04-15"
  return dateStr.split(' ')[0];
}

// ─── Main ────────────────────────────────────────────────────────────────────

/**
 * 主流程：读取源目录所有 .md → 解析并推导元数据 → 排序并分配全局 order → 写出 Astro 文章 → 输出统计。
 * 无返回值；若源目录不存在则以退出码 1 终止。
 */
function main() {
  if (!fs.existsSync(SOURCE_DIR)) {
    console.error(`Source directory not found: ${SOURCE_DIR}`);
    process.exit(1);
  }

  // 确保输出目录存在（递归创建）。
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });

  const files = fs.readdirSync(SOURCE_DIR).filter((f) => f.endsWith('.md'));
  console.log(`Found ${files.length} source files`);

  // First pass: collect all entries to assign order within each company
  // 第一遍：逐文件读取并用辅助函数推导出所有 frontmatter 字段（尚不写盘）。
  const entries = [];
  for (const file of files) {
    const raw = fs.readFileSync(path.join(SOURCE_DIR, file), 'utf-8');
    const { frontmatter, body } = parseFrontmatter(raw);

    const company = extractCompany(file);
    // 未收录的公司默认归入 T5 梯队。
    const tier = TIER_MAP[company] || 'T5';
    // 标题优先取 frontmatter.title，否则用去掉扩展名、下划线换空格的文件名兜底。
    const title = frontmatter.title || file.replace(/\.md$/, '').replace(/_/g, ' ');
    const interviewType = extractInterviewType(title);
    const round = extractRound(title);
    const tags = filterTags(frontmatter.tags);
    const pubDate = extractDate(frontmatter.date);
    const cleanedBody = cleanBody(body);

    // 自动生成 SEO（搜索引擎优化，给搜索结果展示的摘要）描述：公司 + 面试类型/轮次 + 覆盖方向；无标签时用 "AI Infra" 兜底。
    const topicStr = tags.length > 0 ? tags.join('、') : 'AI Infra';
    const roundStr = round ? round : '';
    const description = `${company === '综合' ? '' : company + ' '}AI Infra ${interviewType !== '未知' ? interviewType : ''}${roundStr}面试真题，涵盖${topicStr}等方向`;

    // 输出文件名把下划线换成连字符，生成更规范的 URL slug（网址里的短标识）。
    const outFilename = file.replace(/_/g, '-');

    entries.push({
      file,
      outFilename,
      company,
      tier,
      title,
      description,
      pubDate,
      interviewType,
      round,
      tags,
      body: cleanedBody,
    });
  }

  // Sort by tier then company for order assignment
  // 排序：先按梯队基数（综合→T0→…→T5），再按公司名的中文拼音序，保证 order 分配稳定可复现。
  entries.sort((a, b) => {
    const tierA = TIER_ORDER_BASE[a.tier] ?? 6000;
    const tierB = TIER_ORDER_BASE[b.tier] ?? 6000;
    if (tierA !== tierB) return tierA - tierB;
    return a.company.localeCompare(b.company, 'zh-CN');
  });

  // Assign order: tier base + sequential within tier
  // 为每条记录分配全局递增 order（层级基数 + 层级内序号），前端按 order 升序即可正确分梯队展示。
  const tierCounters = {};
  for (const entry of entries) {
    const base = TIER_ORDER_BASE[entry.tier] ?? 6000;
    tierCounters[entry.tier] = (tierCounters[entry.tier] || 0) + 1;
    entry.order = base + tierCounters[entry.tier];
  }

  // Write output files
  // 第二遍：拼接 Astro frontmatter + 正文并逐个写入输出目录。
  let written = 0;
  for (const entry of entries) {
    // tags 序列化为 YAML 行内数组，如 ["CUDA", "算子优化"]；无标签写 []。
    const tagsYaml = entry.tags.length > 0
      ? `[${entry.tags.map((t) => `"${t}"`).join(', ')}]`
      : '[]';

    // 仅当存在轮次时才输出 round 字段（schema 中为 optional）。
    const roundLine = entry.round ? `round: "${entry.round}"\n` : '';

    // 生成的 frontmatter 字段与 interview 集合 schema 一一对应。
    const output = `---
title: "${entry.title}"
description: "${entry.description}"
pubDate: ${entry.pubDate}
company: "${entry.company}"
tier: "${entry.tier}"
interviewType: "${entry.interviewType}"
${roundLine}order: ${entry.order}
tags: ${tagsYaml}
---

${entry.body}
`;

    fs.writeFileSync(path.join(OUTPUT_DIR, entry.outFilename), output, 'utf-8');
    written++;
  }

  console.log(`Converted ${written} files to ${OUTPUT_DIR}`);

  // Print summary
  // 统计输出：公司总数、层级总数，以及各层级下的文章数与公司列表，方便核对归类是否符合预期。
  const companySet = new Set(entries.map((e) => e.company));
  const tierSet = new Set(entries.map((e) => e.tier));
  console.log(`Companies: ${companySet.size}, Tiers: ${tierSet.size}`);
  for (const tier of ['综合', 'T0', 'T1', 'T2', 'T3', 'T4', 'T5']) {
    const tierEntries = entries.filter((e) => e.tier === tier);
    if (tierEntries.length > 0) {
      const companies = [...new Set(tierEntries.map((e) => e.company))];
      console.log(`  ${tier}: ${tierEntries.length} articles (${companies.join(', ')})`);
    }
  }
}

// 直接执行脚本入口。
main();
