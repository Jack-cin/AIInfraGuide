// 目的：Tailwind CSS（用短类名拼出样式的 CSS 框架）配置——声明扫描范围、暗色模式策略、品牌色/字体/排版（typography）扩展与插件。
// 预期结果：构建时 Tailwind 扫描 src 下的模板与脚本生成工具类（一小段预设样式的类名，如 flex、text-blue）；html 带 dark 类时启用暗色变体；
//           正文（prose）使用链接色、无衬线/等宽字体和自定义行内代码样式。
import defaultTheme from 'tailwindcss/defaultTheme';
import typography from '@tailwindcss/typography';

/** @type {import('tailwindcss').Config} */
export default {
  // 需要扫描以提取类名的源文件路径（不含 docs 下的 Markdown 正文）。
  content: ['./src/**/*.{astro,html,js,jsx,md,mdx,svelte,ts,tsx,vue}'],
  // 暗色模式由 <html class="dark"> 手动切换（与 global.css 中 .dark / html.dark 选择器对应），而非跟随系统。
  darkMode: 'class',
  theme: {
    extend: {
      // 品牌色扩展：Apple 风格蓝色系，供按钮/高亮/链接等使用。
      colors: {
        apple: {
          blue: '#007aff',
          'blue-dark': '#0a84ff',
          cyan: '#5ac8fa',
        },
      },
      // 字体栈（font stack，按顺序依次回退的字体列表）扩展：界面优先 Inter/系统字体，代码块优先 JetBrains Mono，并回退到 Tailwind 默认字体。
      fontFamily: {
        sans: [
          'Inter',
          '-apple-system',
          'BlinkMacSystemFont',
          'SF Pro Display',
          ...defaultTheme.fontFamily.sans,
        ],
        mono: ['JetBrains Mono', ...defaultTheme.fontFamily.mono],
      },
      // @tailwindcss/typography 的 prose 样式定制（prose 类给文章正文提供一套排版样式）：亮色（DEFAULT）与暗色（invert）两套。
      typography: (theme) => ({
        DEFAULT: {
          css: {
            // 正文链接颜色对齐 apple.blue。
            '--tw-prose-links': '#007aff',
            // 取消 prose 默认 65ch 最大宽度，让文章占满主栏。
            maxWidth: 'none',
            // 行内代码：浅蓝背景、圆角与内边距。
            code: {
              backgroundColor: theme('colors.blue.50'),
              borderRadius: '6px',
              padding: '2px 6px',
              fontWeight: '400',
            },
            // 去掉 typography 插件默认给行内代码自动加的反引号。
            'code::before': { content: 'none' },
            'code::after': { content: 'none' },
            img: { borderRadius: '8px' },
            pre: { borderRadius: '8px' },
          },
        },
        invert: {
          css: {
            // 暗色下链接改用更亮的 blue-dark。
            '--tw-prose-links': '#0a84ff',
            // 暗色下行内代码使用半透明蓝色背景。
            code: {
              backgroundColor: 'rgba(59, 130, 246, 0.15)',
            },
          },
        },
      }),
    },
  },
  // 启用 typography 插件以提供 prose 类。
  plugins: [typography],
};
