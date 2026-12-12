# 手書き数字認識

大学の授業で作った手書き数字認識モデルを、自分で書いた数字で試してみたくて、Unityで作ったアプリです。

同じ数字を描いたまま4つのモデルを切り替えて、学習条件によって読み取り結果がどう変わるかを比べられます。

## 試し方

1. Unity Hubで `DS_Minigame` フォルダを開きます。作成時のUnityのバージョンは `6000.0.51f1` です。
2. `Assets/Scenes/SampleScene.unity` を開き、再生します。
3. マウスでキャンバスに0〜9の数字をひとつ書き、`Recognize` を押します。
4. 別のモデルを試すときは、ドロップダウンでモデルを選び、もう一度 `Recognize` を押します。`clear` で数字を消せます。

## 仕組み

キャンバスに書いた数字を28×28ピクセルのグレースケール画像に変換し、Unity Sentisで[ONNX形式の学習済みモデル](DS_Minigame/Assets/mnist_models)に入力します。0〜9のうち、最もスコアが高い数字を画面に表示します。

描画、モデルの切り替え、推論の処理は [DigitRecognizer.cs](DS_Minigame/Assets/Scripts/DigitRecognizer.cs) にまとめています。
