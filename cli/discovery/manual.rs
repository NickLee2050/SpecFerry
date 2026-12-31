mod zh;

use super::{root, Command, Format, Help};
use std::collections::HashMap;

// Let clap render the actual syntax, aliases, defaults and accepted values.
fn translated(command: &Command, path: &str, parent: Option<&Command>) -> String {
  #[cfg(test)]
  assert!(
    !zh::summary(path).is_empty(),
    "Missing manual entry for {path}"
  );
  let mut cmd = command
    .clone()
    .bin_name(path)
    .about(zh::summary(path))
    .long_about(zh::summary(path))
    .color(clap::ColorChoice::Never);
  for arg in command.get_arguments() {
    let flag = arg.get_long().unwrap_or_else(|| arg.get_id().as_str());
    // A nested command can introduce its own global flags, e.g. NP101 probe controls.
    let inherited = arg.is_global_set()
      && parent.is_some_and(|p| {
        p.get_arguments()
          .any(|a| a.is_global_set() && a.get_id() == arg.get_id())
      });
    let desc = zh::description(path, flag);
    #[cfg(test)]
    if !arg.is_hide_set() && !inherited {
      assert!(!desc.is_empty(), "Missing manual entry for {path}: {flag}");
    }
    cmd = cmd.mut_arg(arg.get_id().clone(), |a| {
      if inherited {
        a.hide(true)
      } else if !desc.is_empty() {
        a.help(desc).long_help(desc)
      } else {
        a
      }
    });
  }
  for sub in command.get_subcommands() {
    let desc = zh::summary(&format!("{path} {}", sub.get_name()));
    cmd = cmd.mut_subcommand(sub.get_name(), |s| s.about(desc).long_about(desc));
  }
  let help = cmd.render_long_help().to_string();
  let mut lines: Vec<String> = Vec::new();
  for line in help.lines().filter(|s| !s.trim().is_empty()) {
    let line = line
      .trim_end()
      .replace("Usage:", "用法")
      .replace("Arguments:", "位置参数")
      .replace("Options:", "选项")
      .replace("Commands:", "子命令")
      .replace("[possible values: ", "[可选 ")
      .replace("[default: ", "[默认 ")
      .replace("[alias: ", "[别名 ");
    if let Some(detail) = line.strip_prefix("          ") {
      if let Some(last) = lines.last_mut() {
        last.push_str("  ");
        last.push_str(detail);
        continue;
      }
    }
    lines.push(line);
  }
  lines.join("\n")
}

fn write(
  out: &mut String,
  command: &Command,
  path: &str,
  parent: Option<&Command>,
  format: Format,
  shared: &mut HashMap<String, String>,
) {
  let mut help = translated(command, path, parent);
  // Several compile and bench commands share the exact same argument list.
  if let Some((intro, options)) = help.split_once("\n选项\n") {
    if let Some(first) = shared.get(options) {
      help = format!("{intro}\n选项同 {first}");
    } else if options.lines().count() > 1 {
      shared.insert(options.to_owned(), path.to_owned());
    }
  }
  match format {
    Format::Markdown => out.push_str(&format!("\n## `{path}`\n\n```text\n{help}\n```\n")),
    Format::Man => {
      out.push_str(&format!(".SH \"{path}\"\n.nf\n"));
      for line in help.lines() {
        out.push_str("\\&");
        out.push_str(&line.replace('\\', "\\e").replace('-', "\\-"));
        out.push('\n');
      }
      out.push_str(".fi\n");
    }
  }
  for sub in command
    .get_subcommands()
    .filter(|s| !s.is_hide_set() && (s.get_name() != "help" || path == "specferry"))
  {
    write(
      out,
      sub,
      &format!("{path} {}", sub.get_name()),
      Some(command),
      format,
      shared,
    )
  }
}

impl Help {
  pub fn manual(&self) -> Option<String> {
    let format = self.format?;
    let mut out = match format {
      Format::Markdown => {
        "# SpecFerry 命令参考\n\n由 `specferry help --format markdown` 生成。\
         全局选项在定义它的命令下列出，子命令可沿用。\n"
      }
      Format::Man => ".TH SPECFERRY 1\n.SH NAME\nspecferry \\- 编译、测试和比较端侧推理\n",
    }
    .to_owned();
    write(
      &mut out,
      &root(),
      "specferry",
      None,
      format,
      &mut HashMap::new(),
    );
    Some(out)
  }
}

#[test]
fn manual_keeps_scoped_flags_and_preserves_terminal_help() {
  let tree = root();
  let np101 = tree
    .find_subcommand("bench")
    .unwrap()
    .find_subcommand("np101")
    .unwrap();
  let probes = np101.find_subcommand("check").unwrap();
  let probe = probes.find_subcommand("sampling").unwrap();
  let options = translated(probes, "specferry bench np101 check", Some(np101));
  let action = translated(probe, "specferry bench np101 check sampling", Some(probes));
  assert!(options.contains("--timeout") && !options.contains("--location"));
  assert!(action.contains("采样次数") && !action.contains("--timeout"));
  assert!(probe
    .clone()
    .render_long_help()
    .to_string()
    .contains("Usage:"));
}

#[test]
fn reference_and_homepage() {
  use crate::Cli;
  use clap::Parser;
  let page = super::page(80);
  let narrow = super::page(46);
  assert!(
    narrow.contains("bench model")
      && narrow.contains("--dry-run")
      && !narrow.contains("Browse commands")
  );
  assert!(page.lines().count() <= 24 && page.lines().all(|s| s.len() <= 80));
  for line in page.lines().filter(|s| s.starts_with("  specferry ")) {
    let command = line.trim().split("  ").next().unwrap();
    Cli::try_parse_from(command.split_whitespace()).unwrap();
  }
  let list = Help {
    format: Some(Format::Markdown),
    target: None,
    topic: vec![],
  };
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/cli/reference.md");
  assert!(
    list.manual().unwrap() == std::fs::read_to_string(path).unwrap(),
    "Regenerate with specferry help --format markdown > docs/cli/reference.md"
  );
}
