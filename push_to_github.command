#!/bin/bash
# 双击运行：把 prediction_markets 推到 GitHub（用这台 Mac 上的 SSH 密钥，不需要输入密码）。
# 运行前需要先在 https://github.com/new 建一个名为 prediction_markets 的空仓库（不要勾选添加 README）。
cd "$(dirname "$0")" || exit 1
REPO="git@github.com:Y1zzy6657/prediction_markets.git"

if ! git --version >/dev/null 2>&1; then
    echo "git 现在不能用。多半是刚装的 Xcode 还没同意许可协议，先在终端里运行："
    echo "    sudo xcodebuild -license"
    read -r -p "按回车退出" _
    exit 1
fi

git remote get-url origin >/dev/null 2>&1 || git remote add origin "$REPO"
echo "远程仓库：$(git remote get-url origin)"
echo "提交里用到的作者邮箱（应该只有 GitHub 的 noreply 地址）："
git log --format='    %ae' | sort -u
if git ls-files | grep -q '^data/raw/'; then
    echo "注意：data/raw/ 下有文件被 git 跟踪了，原始抓取数据不应该推送。已停止。"
    read -r -p "按回车退出" _
    exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
    echo "注意：还有没提交的改动，它们不会被推送："
    git status --short | sed 's/^/    /'
fi
echo "将要推送的提交："
git log --oneline | sed 's/^/    /'
echo
read -r -p "确认推送到 GitHub？输入 y 再回车：" ans
if [ "$ans" != "y" ]; then
    echo "已取消。"
    exit 0
fi
if git push -u origin main; then
    echo "推送完成：https://github.com/Y1zzy6657/prediction_markets"
else
    echo "推送失败。如果提示 Repository not found，说明 GitHub 上还没有 prediction_markets 这个仓库，先去建一个空仓库再运行。"
fi
read -r -p "按回车退出" _
