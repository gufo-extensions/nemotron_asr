{
  description = "Gufo with the Nemotron ASR extension";
  inputs.gufo.url = "github:gufo-org/gufo/06aea4c2a05a199eb053e10a14ec6ee4b858673f";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
