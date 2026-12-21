//! Declarative macros reducing PyO3 wrapper boilerplate while preserving docstrings and signatures.

/// Builds a `PyDict` from `"key" => value` pairs.
macro_rules! py_dict {
    ($py:expr, $( $key:expr => $val:expr ),* $(,)?) => {{
        let d = ::pyo3::types::PyDict::new($py);
        $( d.set_item($key, $val)?; )*
        Ok::<_, ::pyo3::PyErr>(d)
    }};
}

/// Builds `crate::args::SequenceArgs` from local parameters of the same names.
macro_rules! seq_args {
    ($codes:expr, $holes:expr, $from_:expr, $to:expr, $depth:expr, $step:expr, $gap:expr, $categories:expr, $data:expr) => {
        crate::args::SequenceArgs {
            codes: $codes,
            holes: $holes,
            from_: $from_,
            to: $to,
            depth: $depth,
            step: $step,
            gap: $gap,
            categories: $categories,
            data: $data,
        }
    };
}

/// Wraps `#[pymethods] impl $ty` and appends standard `to_json`, `from_json`, optional
/// `same_json`-based `__eq__`, and compact getter definitions while preserving every docstring.
macro_rules! py_class_impl {
    (
        impl $ty:ty {
            $( $body:tt )*
        }
        getters {
            $( $getters:tt )*
        }
        json: $jkind:tt ( $to_fn:expr, $from_fn:expr $(, $eq:ident)? )
    ) => {
        py_class_impl!(@munch $ty, [ $( $body )* ], [], [ $( $getters )* ], $to_fn, $from_fn $(, $eq)?);
    };

    // Getter taking (&self, py: Python<'py>)
    (@munch $ty:ty, [ $( $body:tt )* ], [ $( $acc:tt )* ], [
        $(#[doc = $gdoc:literal])+
        $gname:ident ( $gself:ident , $gpy:ident ) -> $gret:ty => $gexpr:expr ;
        $( $rest:tt )*
    ], $to_fn:expr, $from_fn:expr $(, $eq:ident)?) => {
        py_class_impl!(@munch $ty, [ $( $body )* ], [
            $( $acc )*
            $(#[doc = $gdoc])+
            #[getter]
            fn $gname<'py>(&$gself, $gpy: ::pyo3::Python<'py>) -> $gret {
                $gexpr
            }
        ], [ $( $rest )* ], $to_fn, $from_fn $(, $eq)?);
    };

    // Getter taking (&self)
    (@munch $ty:ty, [ $( $body:tt )* ], [ $( $acc:tt )* ], [
        $(#[doc = $gdoc:literal])+
        $gname:ident ( $gself:ident ) -> $gret:ty => $gexpr:expr ;
        $( $rest:tt )*
    ], $to_fn:expr, $from_fn:expr $(, $eq:ident)?) => {
        py_class_impl!(@munch $ty, [ $( $body )* ], [
            $( $acc )*
            $(#[doc = $gdoc])+
            #[getter]
            fn $gname(&$gself) -> $gret {
                $gexpr
            }
        ], [ $( $rest )* ], $to_fn, $from_fn $(, $eq)?);
    };

    // Append __eq__ via same JSON, then emit the single terminal arm
    (@munch $ty:ty, [ $( $body:tt )* ], [ $( $acc:tt )* ], [], $to_fn:expr, $from_fn:expr, eq_json) => {
        py_class_impl!(@munch $ty, [ $( $body )* ], [
            $( $acc )*
            fn __eq__(&self, other: &Self) -> ::pyo3::PyResult<bool> {
                Ok(self.to_json()? == other.to_json()?)
            }
        ], [], $to_fn, $from_fn);
    };

    // Single terminal arm
    (@munch $ty:ty, [ $( $body:tt )* ], [ $( $acc:tt )* ], [], $to_fn:expr, $from_fn:expr) => {
        #[::pyo3::pymethods]
        impl $ty {
            $( $body )*
            $( $acc )*

            /// Serialise to a JSON string.
            ///
            /// Returns
            /// -------
            /// str
            ///     JSON representation accepted by ``from_json``.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the object cannot be serialised within the memory budget.
            pub fn to_json(&self) -> ::pyo3::PyResult<String> {
                let f: fn(&Self) -> ::pyo3::PyResult<String> = $to_fn;
                f(self)
            }

            /// Reconstruct an instance from a JSON string written by ``to_json``.
            ///
            /// Parameters
            /// ----------
            /// text : str
            ///     JSON string produced by ``to_json``.
            ///
            /// Returns
            /// -------
            /// Self
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the JSON is malformed or fails validation.
            #[staticmethod]
            pub fn from_json(text: &str) -> ::pyo3::PyResult<Self> {
                let f: fn(&str) -> ::pyo3::PyResult<Self> = $from_fn;
                f(text)
            }
        }
    };
}
