use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// モデルのファイルが読めないか、対応していない形式になっている。
    Model(String),
    /// 文章や指定が正しくない。
    Input(String),
    /// GPU が使えないか、GPU の計算に失敗した。
    Gpu(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(why) => write!(f, "モデルを読めません: {why}"),
            Error::Gpu(why) => f.write_str(why),
            Error::Input(why) => write!(f, "入力が正しくありません: {why}"),
        }
    }
}

impl std::error::Error for Error {}
