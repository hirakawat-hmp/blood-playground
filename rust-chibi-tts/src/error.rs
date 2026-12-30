use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// モデルのファイルが壊れているか、対応していない形式になっている。
    Model(String),
    /// 読みや話し方の指定が正しくない。
    Input(String),
    /// 単語の辞書や読みの書き方が正しくない。
    Words(String),
    /// 1 回で作れる長さを超えている。文を分ければ読める。
    TooLong,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(why) => write!(f, "モデルを読めません: {why}"),
            Error::Input(why) => write!(f, "入力が正しくありません: {why}"),
            Error::Words(why) => write!(f, "単語を登録できません: {why}"),
            Error::TooLong => write!(f, "長すぎて 1 回では読めません。文を分けてください"),
        }
    }
}

impl std::error::Error for Error {}
