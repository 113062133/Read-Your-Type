#!/bin/sh
# macOS only. Render independent synthetic speech controls to disk, never play them.
set -eu
folder=${1:?Specify an output directory}
mkdir -p "$folder"
say -v Meijia -o "$folder"/train_a.aiff '現在我們來看一下今天的課程安排，先說明上週作業中常見的問題，然後請各組輪流展示實驗。記得先把投影片準備好。報告結束後會有五分鐘的討論時間，如果同學有想法可以直接提出來。接著我們再回到課本的第三個章節，討論今天的第一個範例，大家可以先看一下上面的表格。'
say -v 'Eddy (Chinese (Taiwan))' -o "$folder"/train_b.aiff '我們先把材料分成幾組，每組都採用相同的方式進行實驗。首先將溫度調整到室溫，接下來測量容器內部的變化。請同學留意時間，每隔兩分鐘記錄一次結果，最後再把這些資料彙整成圖表，交給助教。那麼大家如果都沒問題，就可以開始進行實驗了。'
say -v Daniel -o "$folder"/train_c.aiff 'The next session begins in just a few minutes. Today we will talk about the weather, travel time, and how to make a decision with limited information. During the session we will look at several examples and discuss how they compare. Please look at the question on the screen. You can raise your hand when you have an answer ready.'
say -v Tingting -o "$folder"/test.aiff '接下来请大家看看这个例子，图中有三种颜色，分别表示不同城市在一个月内的降雨量。比较的时候需要注意，这些数据都是最近一年的记录，每个月份的数字都会有所不同。第二页展示的是各地的平均气温。这里也列出了夏季和冬季的差异，各位可以自己对照一下，想想这些变化可能的原因。'
