# 手書き数字認識

大学の授業で作った手書き数字認識モデルを、自分で書いた数字で試してみたくて、Unityで作ったアプリです。

同じ数字を描いたまま4つのモデルを切り替えて、学習条件によって読み取り結果がどう変わるかを比べられます。

## 試し方

[ブラウザで試す（Unity WebGL版）](https://yashunx-ds-unity.vercel.app/)

1. 右の黒いキャンバスにマウスで0〜9の数字をひとつ書きます。
2. `Recognize` を押すと、判定結果が `predict` の横に表示されます。キーボードの `P` でも判定できます。
3. 左のドロップダウンでモデルを切り替え、もう一度 `Recognize` を押すと、同じ手書きの数字で結果を比べられます。
4. 書き直すときは `clear` を押します。

WebGL 2に対応したPCブラウザで開いてください。初回はUnityと4つのモデルの読み込みに時間がかかります。

## Unityで開く

Unity Hubで `DS_Minigame` フォルダを開き、`Assets/Scenes/SampleScene.unity` を再生します。使用したUnityのバージョンは `6000.0.51f1` です。

## 仕組み

キャンバスに書いた数字を28×28ピクセルのグレースケール画像に変換し、Unity Sentisで[ONNX形式の学習済みモデル](DS_Minigame/Assets/mnist_models)に入力します。0〜9のうち、最もスコアが高い数字を画面に表示します。

UnityエディターではGPUで、WebGL版ではブラウザ上のCPUで推論します。手書きの画像はサーバーに送信しません。

描画、モデルの切り替え、推論の処理は [DigitRecognizer.cs](DS_Minigame/Assets/Scripts/DigitRecognizer.cs) にまとめています。
