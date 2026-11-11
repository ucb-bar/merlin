# Generated offline for one source-derived, registered-compiler gate K32 image.
# OpenOCD config and physical JTAG use are separate from preparation.
proc readhex {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  return [string tolower $hex]
}
proc checkhex {label actual expected} {
  if {$actual ne $expected} { error "$label mismatch: got $actual expected $expected" }
}

set case_name "compiler_gate32_k32_profiled"
set activation_words {bfe3bfa1 3f1a3de2 bf11befc beacbf42 bf3f3f0e bf34be62 bf5d3fd6 3fa0bd43 bf553f89 3ff13f09 3eca3eca 3e09bf7b 3ea3bfdb becfbeb7 bf964002 3f8c3eab bfba3ecd 3d9c3e63 bed53fc1 3defbfb9 3ea2bfa7 bf63beb9 bfba400e 3f8d3dba bff8bfb5 bec3be38 3efabe12 3c47bd1f 3f303f1a bf6f3d96 be6a4048 3e8dbefc bf93bed6 bf6f3e10 bec13ed4 bedabff8 3e883f87 bf29bf8b 3e8e3ff2 3d79bf0c bfc4bd19 3f51bc7a be49bec6 3f08bfb0 be74bf94 be45bf26 3cc23f3f 3f71be77 bf24bf09 bd2d3d69 be133f77 bf67bfb5 be813edc bea2bf0b bfe73f9a 3f2ebf06 c01b3f30 bf543e49 bf853ea3 bc7bbfcc be2e3f2a 3f49bf37 bdb43f7a 3f66bf8b bf1fbea7 3f97be43 beed3f1a 3e10bebd 3e12bce1 3efebf8a bf7f3fd5 3fd2be30 bfb2be26 beccbe76 bef6be98 bf90bf3f be6ebd9f 3e4bbfa6 bf3d4013 3f203e88 bf48bf29 3f73bf1a be743ea7 3ef2bf5f bde73fc9 be62bf0c bf724033 3fc3bea8 bf65beba 3e253f39 bf09bedd 3ef3bf92 3f7a3f5d beb73f4f beb94009 3e12bf95 bfc2bf7e bf63be8f bec5be4a be4dbfaf bee63e8a be06bf7b bf583feb 3f44bf40 bfb4be9a bed6bf42 bf763fc0 3ea2becc bf6bbf97 bf66bf9e bf684009 3f5b3f25 c0033e24 be45bf72 be1fbec5 bf8cbf33 bd34bef0 bd66bf73 3f1d4007 3f9d3fa3 beba3d2d 3f96be8b bef03f63 3fd3beb6 3f323e65 bf73bf66 bf94402d 3fb23f6d bfd8bf3d bf2b3edc bf713e04 bdfdbf94 bf313e27 bee8bfc7 be913fd0 3ed9bf23 bf8d3e84 3edc3ea0 3e6e3ede 3fc9bf96 3da3bf8b bf6fbf05 bf2a4026 3f933f4a bf95bf0e be71bf14 bead3ec2 3c15bf82 be3a3d9d bf3cbf37 bfa73fad 3f25be8c bfd3be40 3faf3f59 bee53f51 3f88bf76 3f70bf84 bf86be96 3f8b4011 3fc3400e be89bf3e bf853f2f beff3f35 3f35bfbc 3f173f2b bf8bbf8f bfa44003 3efb3f14 bf7f3f0a 3ebcbf14 bf033f93 3eebbfbe 3f73bf05 bf29c00c 3ec7402e 3f37bd47 bfce3f23 3f713f90 3d853eb0 be9fbf81 be0dbf97 be763ea3 bec03fc1 bf1ebe45 bf9bbf61 bec7bebb bf6ebf21 3f62bf0c 3f5dba5c bf76bd46 3e5e4025 400d3f7a bf92bf2c 3faf3eab bf20bf0e 3f24be47 3f9cbce0 3e533f1c bf74400f 3f723f4b bf4ebe63 bdff3e2b bf2c3f82 3ecdbf83 bf22bdb1 bf95bf9f bf223ff6 3d143f64 c018be1e 3e27bf4b bfac3e1c 3f2dbeb4 3f0fbe92 3e53bec7 be044020 3fae3e59 bf8ebd43 3f5f3f1c 3e32bee8 be623db2 3f4abee8 3f223eef beb73fa9 4004bf0a bf483f56 3f233ed4 beb93e8f 3c97bf92 3f8dbe77 3ecb3f26 bf9f4005 40003f32 bfcfbede 3f963e3b bf783d28 3f80bfcf 3f04bf92 bf0d3ea6 3e9e3f9b 3fb0bf3f bfc73f3e 3f713f87 bf79bec0 3e2abfa6 bcc3bdbf bd22bf11 bee94002 3f563d6e bf8ebf9c bdd5bedd be263f28 bf35bf01 bf303f49 3d83bf94 bf923fec 3f5fbf09 bfd8bf1d 3e9abeda bf5fbf22 3c7a3f5e bfdc3e3d 3dc23fc9 bf263d29 bec33d54 bf81bf43 bf35bf7f 3f2b39b7 3f72bef8 bf59beac be713eac bf8bbeca c0003ea9 bf98bf8d bdd4be46 bf5c3eaa 3f98be64 bf793f0d 3f703f24 bfbdbf6c bf673d9b bf77c004 3eb5be14 be81bd1a 4015bf83 bf1f3ed5 3f06bf78 bea1be5c bf9a3d76 3f46bfae 3f1d3f1a be903e3c 401c3f00 bf01beef bfbe3ed4 bf79bfaf 3dc93e8b be9cc031 bf6a3f52 3e4cbf52 4000bf7f bec1be09 bdf93dd2 3bfcbdad bfc2bf0f be1ebf82 be11bfd6 bf30bff9 3e5bbf46 bf863e9d be903e04 c03dbeb0 bfa3bf01 bf75bfb3 bf833f39 3d7a3f29 3fcb3f58 bf473e4e bf503f94 bf41be0c be7dbea1 bf4dbfa1 c000bfb4 be0e3ede 3f86bfbb bf43be09 3e9abbfe c031bd22 bfe43f05 bf47bf62 bf08bf90 bf9b3f4b 3f533f0e bf6a3f15 3ec23f8c bf5abec0 bf4c3f8a bfadbf9b be68c009 bfe0bf87 3f1fbf5f bf723f85 bf013d4c c0203f16 bfbc3e02 bd8fbf36 bf20bfc7 bf583f3b 3f0e3f16 bf673f35 bf4c3ed8 bfc03ea0 be5abf75 bf6abfed bed2bfa5 bf973eaf 3fcc3dbc bfb93f1e bee03cfd bf3cbeb3 bf503ed9 bf9bbf41 bee7be2e be13be20 3fbfbf95 bf8bbf80 3f653d80 bfb7bf87 bfc13ed4 bf09c00c bf69beca bee03e33 3f6fbf45 be37be62 3e733eca 3e7cbe0f bf9b3f89 bf6dbf85 bfcfbf77 bfaabd2f 3e69bfc0 bf5f3f49 3f34be6f bfd3bdfd bfafbdf5 bf1ebf8e bf64bfbb bf29bec0 3f4e3f00 bf5fbcb3 bf0c3e72 bf1a3d89 becebdd0 bfafbf95 bf6ebe9b bccb3f2b bd23bfbc bec9bd51 bd283dce bfb1be77 bf7cbe2b bf82bf31 bf3d3e3a 3e863ef9 3fb7bdb9 bf76bf56 be183f79 bf06be8d bfa23eee be3fbea8 3d97bf53 bdbabf32 3e5ebf9b bf34bf29 bf97bd34 bfd0bf04 beee3f74 3f3b3da0 3f36befc bf80bf4f 3f39bf61 bfebbe14 bfc5beec c033bf00 be9ebe41 3f1cbf94 bf493e68 bf13bf78 4020c004 bf4b3cb2 bf26beae bfb7bf01 bef8be9f bf99c004 bf33c037 3f80be60 3f6f3f48 bf6e3f75 be8ebf00 bf8c3ee0 bff53f10 bef93f35 bddebf98 bff7be9b be51bfe2 bf77bf07 bf333fb0 bffa3eb8 3d2f3e7d bf97be53 befcbfed bfa23ec1 3e81bf7d bf773f15 3dde3e0b c0343f2d bfb23e06 bf16be4d 3cda3eae bf9c3eb7 be8ebea8 bf3abf38 3f9d3edd bfa0bfbe bf15be06 bfcebf73 bf45bf41 bf56be0b 3f9dbe6a bf5c3eec bb7b3f6c bfaa3f8e bfa0beb1 bf7fbfa2 3f6fbfa9 bdf4be72 3ed0bf99 beeb3e56 3e173f1f bff73f82 bfbcbeb9 bf0abe86 bebdbfd8 bf493f1e 3f3abf18 bd883d6f bee03f05 bfc8bdcb bfcdbe2b bf2bbf96 bfd9beaa bebebe3e 3f63bf9a bf4bbeb1 bec23ebe bfeabea2 bf2cbf1c bed6be86 bdbbc007 bfc83e99 bc643f3e bf3b3f4f bea63fb0 bfad3f40 bea03e9c bf3cbeb1 be0bbf9f 3ea8bfaa 3f25becf becabde6 bfa83f1a bfdabee3 bf9e3d5e}
set weight_words {dce5cd59 dadeddd7 e0dfc4ea e4e350dd 695f5fda 54484c63 61625ce0 6465546d 5e596160 d84cdfdd 59586062 d6e660d7 6064605f 626158e8 66555367 4156de5b 63ede8de 615ad763 e3e455e2 5a4063dd dbcb615c dde7dce0 66dad9e4 e8585e4c 60d5dad4 e2ddbfdf c05962eb e8d2ece1 59644dda d85de4df d8cf64e4 e162574a 5c60535a e8e961e2 e4ee5ce5 de623866 606254df 6965e7ec 4cca6dea dc65555f e3d8dbc0 375ddab1 64e64fb8 63485a63 dacbe066 61b8ccdf dfe05d60 bedae8e1 e2e268df 5b6556d6 dc4cecea 5b5b64e8 e35ae050 de665660 ba65d963 5e5fe95e e563e2e4 675d615b 61d169dc 60e45638 68ec65e2 5ad9c6d9 54d454ea 5d5f6860 5ce6ce4b e1dddce2 e241b84c 4ddcda52 dceb5ce9 54e264e7 e666d85a 585163e8 66534e5b e9595d5c 6a5e41b8 cddbccd8 cc59d862 5b5f58e4 e767e7ed db666461 db5b5cdb 5ce7e0c2 63535863 dc5a60d5 53dbe75f 5d5359e9 54b6d965 595d58c6 575669d8 61e4dde5 59685b49 67c6e3ec e7ead8ea d1df5f53 e547e661 4a5fd7e4 56ddbccc e65c5a53 6958594f 6ce45463 59d757dc eae5e167 666acd58 d4dce4e8 586e5fc0 e366e4df 53c4ef5c 6169e35e de595ade 675c6ad9 57dadde3 48dc58df e13e5867 615a41e2 51e55ad5 5b63e059 dee852c8 e76245e7 66635f5f e1e7dd56 d76e3666 e74be0e3 63d5ba59 4e5bdde6 4be266da c66168ec cd5b5f5e e06a426c 6452d165 d5e565e8 62625cdd 69ba635a 69ebdb61 dd616b56 666358e8 d5c85d69 e5e06ae1 dae3e166 67e15ad6 e4d960d9 e15b5957 66ed6039 5be25b33 be5660e5 ea59d2db b8da67d5 5f5bbaeb 4edd6667 cd526659 e251d957 4a4b4bd0 e4645138 65e06163 68cc6057 d4e24adc 6ade58ed 60d3eae3 eed9d1dd e167e5cf dce6e2ec c15a5756 51e86258 dee06254 6b4e4ae2 da66e747 c8e7daea b8d952e6 dade6e5a e65bd9e4 cedc49d9 4fe36de4 63c6e141 585ddae6 d0dee560 e5e15952 5beac24d 595ee45e e8543669 e05dd95b d164e5cd 535d67e1 e1d359e4 5668d35a 6bdad9e4 5964c9e2 2955e3e0 5956dc52 61d76de2 60626060 df5d58eb e96c5b5d e2d3e06d e548e065 e162d9e1 38e05c5a dfd95f5a b764dbe2 e7595e68 cf56d96b e267e866 57586758 c46d6056 6633dde7 61e05463 69e34edb e25ddd4e e0c038dc e1633b54 ccd9e344 d4e664e8 5c57dad6 5cd4dde5 5a5a534c 60d9e936 d8da43df 4c59e245 ec645567 54eae668 54bdda69 5ce8d85d 5a615558 eb52d0db 5c524ee8 44c9decc 65e25b52 dee4d2e8 4cd450e9 b468dce1 e55951dd e95d673e 65e4db6c e86555da e359c8e2 5c5756e8 dfdfe9d5 69da5b5b da4f5adc ddde665a 59e5e769 d9675a58 dcdce2e9 e0f0dad7 5864de67 e264c864 3fe25058 6ae767d8 e8eb6be9 59d958b2 52546159 d05fe0cb 475d615a 49dee4e1 ead76059 58dad5db cb61645f 64d760d9}
set expected_words {bd80bda3 bcc6bc02 3d0b3d00 bd86bc42 3d2c3de4 3c843d3c 3d843dfa bd623cf7 bdf6bde4 3d633d8c 3d403e19 bd34bde7 3d953dfe 3db9bda6 3da63d99 bc243d9c bdd7bd48 3cb23d26 3dbd3dd5 bd60bdd0 be003d35 bc38bd1c bc863e18 be363d22 bd8cbdb4 bd3e3d78 3dbc3ded 3e01be84 be1a3dbf bdbdbc68 3c313d0c be3cbdd3 bc5e3bf8 bd19bdd2 3ddc3e84 3d14be46 bd103e0c bd803c55 3d19bcf8 bdd1be25 bd7bbc91 3d803dfb 3c8c3e58 3c34bdf9 bd013e2a 3dacbd2e 3dbabcc8 bcfabcb4 bd16be34 3bd43c60 3e0d3da8 bd2bbdfe bd5d3e31 3de63cce 3c123e0e 3d3b3df9 bcb0bc80 bd95bdd1 3dfd3c22 bd5abdaf 3cd43d85 3c173cd0 3ce83d70 bccabd36 bdf2be37 bdad3e00 3e2dbc90 bd3bbd50 bd513dbe 3e32bd8c 3d523e5e bd813d94 bdc0bc4c bc3ebca2 3de53e0d bd2cbd0c bcbc3dcd bca9bc79 3c8b3e33 bcb83d85 bd8bbe71 be0d3d43 3e3a3cbc bcc5be14 bdeb3e1d 3dec3d68 bda93e3b bda23ddc bc6dbdf6 bdb8be17 3d75bdb2 3ccdbe13 bdd53db2 3ddb3c64 bd973dcd bda53d0e be04bd78 bd38bcc0 3de53d8a 3d48bdbe bdc03e2c 3dd23cd8 3b683d92 bdcbbce3 be41bd4d bcfc3e63 3e1b3def bd0cbd26 bd983d5c bdc2bd7f 3de23d86 be643b98 be253a60 bb903e1a 3d923e70 3caebdc3 bc923e31 bce6bd7d 3d1b3dfc bc943ca8 be0dbe74 bdea3e2e 3e06bb98 bda0bde6 be643d56 3da5bd16 bd153e13 be563e22 bdf4bd5e bd813c32 3df53dec 3d7dbd9e bd783e12 3c173ce0 3d63bc07 bb703d41 be65bde5 bd683db9 3da93d01 bd08bd50 be383d0e 3d4dbd9e bc6e3dc9 be583da7 bdfabc1c 3cbe3d81 3d2e3dab bd20bd70 3d263dca 3c32bd2a 3d4a3cce bdf4bd3c be25be17 bd993e25 3df03e23 3d92bdf1 bd1e3d90 3c413a08 3c5d3cd0 bd82bba2 bdabbe12 bd93bcda 3e2c3db8 3cb2be1c be0a3d31 3d0a3cf6 3bbcbc7e bdb23c40 bd3cbd58 bdae3e3c 3e513e90 3c9ebe7e bde73e1d bdb6bcdc bd303c04 be2cbc6a bd9cbdb1 3c90bd6e 3c123d8d 3ce9bdb0 3a603e33 3e173d20 3d8cbd88 3e2c3d9c be18bdbc be023e0a 3e36bab2 3d8dbd13 bdd53d99 3ceabbf0 be0b3e5a be293db0 bd9fbe3e bd0b3d19 3e04bd89 bc84bdcc bdc03c48 3e033b20 bd903e40 bd833ddc be04bd7e bc853de7 3d813dfc bdd0bd76 be1abd2c be0ebd48 3d323de6 be763d50 bda4bd67 bda13dfa 3e3c3c7e 3a20bd9e bd6f3d76 bd243c3c bd913dec bdc23dca bc69bd8d bd1c3c14 3da5bc88 3df7bde6 3bd83d7e 3dc4bd28 bcec3e88 3d8b3db6 bddabe34 bca6bccc 3df33caa 3c7ebe3a bcad3d90 3e0abd14 bca43e56 bc783dee bdc5bdd7 bce93e08 3dbfbc7c bc9cbd82 bda63e02 3e2bbd07 bd4e3dde be2dbc8b bd05bcf9 bd38bd8b 3d903da8 bc26bd90 bd013d9e 3d133c90 bd0c3dfc 3db43e17 bdb1be2b bd4c3cc5 3e433d9b bc0fbdc5 3d2f3e3e 3c313cc0 3d7c3dce 3a803d1c be913d3c 3dbabd72 3c9abc17 3d883d70 bd103cf6 3c8a3d16 3d89bd28 bdf9bd46 bde83e22 3df13cb0 3bc83ce2 be0dbd00 3d81bc54 bdca38c0 3c8a3e0a bdd6bc42 bd8cbd86 3d4d3c62 3df9bc97 be7a3da7 bd823cbf 3d6f3cc4 bbb43c28 bde3bd40 bc4cbdc0 be673d12 3e19bb70 be4abda0 bd643d55 bdf43c8f 3e08bdd4 be213e5c 3d74be2d be103cb8 3dfebd58 bd743d66 be083c34 3de93da2 bccbbe5c bddd3e89 3ce2bd39 3d45bb20 3e043e29 bc48bd2a bde0bd1e bdde3da8 3db73d98 bd9e3de7 bd50bdd8 3de8bd5c 3d9cbd50 bcce3df2 bd04bcc0 3e063d96 bca6bd20 bd6b3dd4 bd7fbd5e bcc8bc98 3dd6bc96 3c3a3c32 be283e19 3e193d88 3be0bded bd5f3d8e 3cb0bd40 3d9cbd34 3d51bd82 be0ebdaa 3bc83d74 bd283cb7 3da43d5a bd363cb6 bdc7bc83 bdca3d8a 3d38be13 be0abc40 3c663e1a bc443d2e 3d8f3d10 bdc4bcd8 be24bd41 3da4bdc0 3d83bd60 bcd6bd9b 3d063d33 3c543d3c 3d56bdb8 bdcd3daf be2b3c35 bda33b90 3dffbe2c bc30bd30 bd6e3d91 3d613bad bcb5be09 babc3da3 bd2cbdf5 bd753cc6 3e13bd88 be20bda4 bd463d8c bbe33db2 3e0ebd42 bdf33de9 3d7abe06 3c323c50 3c803bba be6e0000 bd04bd18 3d09bc3e 3d8dbd02 be353d9b bc8f3cff bdb93dbe 3d8e3d71 bddebca4 bcbe3ddb bdd83d2f 3df23dd6 be053dea bd78be10 3dc2bd8c 3dc03cfb be56bd22 bd293c64 bcecbd6e 3d8d3d6b bd16bd7c bd9fbda1 bd703c2b 3dbcbd21 bcdbbcea bd833cfe 3d873c72 3dabbdbd bda63ded bda03b62 3df93d40 3e073d54 be33bd28 bd193d0a 3a44bc03 3dc63d31 be063d1d bc95bd4e bcacbc44 3d0a3cdc bdf8bd07 bdbe3c82 3cdb3cdc 3d19bd1c bdad3db8 bdd43d83 3d913d4e 3d7f3d43 3d243d44 3baebd5e bd78bc40 3cbabc4a be2c3e0e bc8abe63 0000bc00 3e31bd56 bd5b3d77 bda2bcb7 3e2e3d8d 3cc6be2d bdf53e28 3e2fbe48 bd5bbb70 3e223dc1 be023bc0 be02bd26 bb433ca4 3c1ebdca bd943e30 be213e0d bd4a3cb6 bd25be29 bdb5bd4c 3d3d3df9 be02bd42 3d8e3e1a be083d96 be1d3d1d 3d843d80 3e163c71 3db0bcfb bc8bbc16 3d3e3d9c 3d28be31 bd903d6b be443d8e 0000bcc4 3dc9be1b bd14bdbf 3ce53d9f bde43d34 39a03cb6 bd943c8a bcabbe14 3d8e3c06 3ce0bca1 be4b3dba bda4bca4 3e23bc11 bc8ebd05 be0cbc86 be203ce5 bd0cbc6c 3de6bd1f 3d04bdb5 bd463def bd3c3bc8 3cbabd80 bde03c91 be363e71 3def3c96 3e02bc54 3dc2bd6c 3e113da6 bd4f3d7c 3d30bd44 bdcfbd24 bdf23e15 3d0e3c5e 3df2bc5e bdc5bd30 3d20bc24 3c903d52 bd89bc34 bca23da2 bd10bcb6 3e073bae 3e063d3a 3bcebd3c be07bd3c bc563d8d 3ceebc38 bd0b3db0 be8d3e05 3b183ba4 3cc2be15 3d7b3c24 3cf83dd8 3d463d04 bc11bcd4 bd59bd98 bd1ebd80 3d0bbcfa 3cdebd37 3d163cd4 3c38bbe8 3d5e3c52 3cfbbde4 bda63e39}
set image_words {c0002f73 c11f1073 00021237 00021107 00021237 10020213 07a07183 3780105f 00100093 01c01067 00021187 00021237 20020213 01f01067 89107f57 07f07183 00020007 00021237 30020213 01f01067 00000077 01b01067 8bf07257 07f07183 04001067 08048077 00001067 0c006077 01f01067 14000077 03e01067 10001177 01f01067 07045257 04001067 00023207 00021237 40020213 01f01067 00023287 02101067 c1009073 c0002f73 c1102ff3 41ff0f33 c11f1073 00000073}
set save_word_count 1282
set output_word_count 512
set activation_word_count 512
set weight_word_count 256
set vmem_guard_address 0x20083ffc
set activation_address 0x20084000
set weight_address 0x20084800
set output_address 0x20084c00
set fixture_sha256 "6db9e01bd81058b2413cc5040a727bb823ad35e4f072839084da3e38675cd1bb"
set image_sha256 "ed63e3e00061fb15e27f9ccbf2c3fcdf61b9979dbd24db7f1b07538d466bfaf6"
set model_receipt_sha256 "82d1016727ae11024e3639fe3990be62a479e995af2ddddd5736385dbb5cce6d"
set model_cycle_csr 474
set model_instret_csr 46
set host_may_be_halted 0
set atlas_may_be_running 0
set vm_saved 0
set im_saved 0
set vm_touched 0
set im_touched 0
set original_vm {}
set original_im {}
set result [catch {
  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} {
    error "unexpected host MISA: $misa_line"
  }
  echo "HOST_MISA=$misa_line"
  mww 0x00040018 0
  checkhex EXEC_STOP [readhex 0x00040018] 00000000
  set prior_status [readhex 0x00040008]
  if {$prior_status ne "00000001" && $prior_status ne "00000005"} {
    error "unexpected prior Atlas halt status $prior_status"
  }
  echo "STATUS_BEFORE=$prior_status"
  mww 0x00040010 0
  mww 0x00040014 0
  mww 0x00040004 0
  checkhex DBG0_CLEARED [readhex 0x00040010] 00000000
  checkhex DBG1_CLEARED [readhex 0x00040014] 00000000
  checkhex INSTRET_CLEARED [readhex 0x00040004] 00000000

  # Save the complete fixture window and one word guard at each end.
  for {set i 0} {$i < $save_word_count} {incr i} {
    lappend original_vm [readhex [expr {$vmem_guard_address + 4*$i}]]
  }
  set vm_saved 1
  echo "VMEM_SAVED=$save_word_count WORDS"
  for {set i 0} {$i < [llength $image_words]} {incr i} {
    lappend original_im [readhex [expr {0x00020000 + 4*$i}]]
  }
  set im_saved 1
  echo "IMEM_SAVED=[llength $image_words] WORDS"

  set vm_touched 1
  for {set i 0} {$i < $activation_word_count} {incr i} {
    mww [expr {$activation_address + 4*$i}] 0x[lindex $activation_words $i]
  }
  for {set i 0} {$i < $weight_word_count} {incr i} {
    mww [expr {$weight_address + 4*$i}] 0x[lindex $weight_words $i]
  }
  for {set i 0} {$i < $output_word_count} {incr i} {
    mww [expr {$output_address + 4*$i}] 0xa5a5a5a5
  }
  for {set i 0} {$i < $activation_word_count} {incr i} {
    checkhex ACT_$i [readhex [expr {$activation_address + 4*$i}]] [lindex $activation_words $i]
  }
  for {set i 0} {$i < $weight_word_count} {incr i} {
    checkhex WEIGHT_$i [readhex [expr {$weight_address + 4*$i}]] [lindex $weight_words $i]
  }
  echo "OPERANDS_VERIFIED=768 WORDS"

  set im_touched 1
  for {set i 0} {$i < [llength $image_words]} {incr i} {
    set address [expr {0x00020000 + 4*$i}]
    mww $address 0x[lindex $image_words $i]
    checkhex IMEM_$i [readhex $address] [lindex $image_words $i]
  }
  echo "IMEM_VERIFIED=[llength $image_words] FIXTURE_SHA256=$fixture_sha256 IMAGE_SHA256=$image_sha256 MODEL_RECEIPT_SHA256=$model_receipt_sha256"

  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 60} {incr attempt} {
    set status [readhex 0x00040008]
    if {$status eq "00000005"} { set finished 1; break }
    if {$status ne "00000000" && $status ne "00000001"} {
      error "unexpected Atlas status $status"
    }
  }
  if {!$finished} { error "$case_name did not ECALL within 60 bounded status reads" }
  checkhex STATUS_ECALL $status 00000005
  checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000
  # This compiler image does not write snapshots to DBG0/DBG1. The MMIO
  # cycle counter runs even while halted, so a JTAG bracket is not kernel
  # time. The retired-instruction counter was cleared before launch.
  scan [readhex 0x00040004] %x delta_insts
  echo "ATLAS_INSTRET_RAW=$delta_insts"
  if {$delta_insts < 1 || $delta_insts > 1000} { error "invalid instruction delta $delta_insts" }
  echo "MODEL_CYCLES_REFERENCE=$model_cycle_csr BOARD_KERNEL_CYCLES=DBG1_SNAPSHOT"
  echo "ATLAS_INSTRET_SAMPLED=$delta_insts MODEL_INSTRET_SAMPLED=$model_instret_csr"
  checkhex DBG0_COMPLETION [readhex 0x00040010] 00000001
  scan [readhex 0x00040014] %x kernel_cycles
  if {$kernel_cycles < 1 || $kernel_cycles > 10000000} { error "invalid kernel cycle delta $kernel_cycles" }
  echo "ATLAS_KERNEL_CYCLES_SAMPLED=$kernel_cycles MODEL_KERNEL_CYCLES=$model_cycle_csr"
  for {set i 0} {$i < $output_word_count} {incr i} {
    checkhex OUT_$i [readhex [expr {$output_address + 4*$i}]] [lindex $expected_words $i]
  }
  echo "OUTPUT_MATCHED=$output_word_count WORDS"
  checkhex GUARD_BEFORE [readhex $vmem_guard_address] [lindex $original_vm 0]
  checkhex GUARD_AFTER [readhex [expr {$output_address + 4*$output_word_count}]] [lindex $original_vm [expr {$save_word_count - 1}]]
  echo "GUARDS_MATCHED=2 WORDS"
  mww 0x00040018 0
  checkhex EXEC_FINAL [readhex 0x00040018] 00000000
  set atlas_may_be_running 0
} failure]

set stop_rc 0
set stop_failure ""
if {$atlas_may_be_running} {
  set stop_rc [catch {
    mww 0x00040018 0
    checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000
  } stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"
}
set vm_restore_rc 0
set vm_restore_failure ""
if {$vm_touched && $vm_saved && !$stop_rc} {
  set vm_restore_rc [catch {
    for {set i 0} {$i < $save_word_count} {incr i} {
      mww [expr {$vmem_guard_address + 4*$i}] 0x[lindex $original_vm $i]
    }
    for {set i 0} {$i < $save_word_count} {incr i} {
      checkhex RESTORE_VM_$i [readhex [expr {$vmem_guard_address + 4*$i}]] [lindex $original_vm $i]
    }
    echo "VMEM_RESTORED=$save_word_count WORDS"
  } vm_restore_failure]
}
set im_restore_rc 0
set im_restore_failure ""
if {$im_touched && $im_saved && !$stop_rc} {
  set im_restore_rc [catch {
    for {set i 0} {$i < [llength $image_words]} {incr i} {
      mww [expr {0x00020000 + 4*$i}] 0x[lindex $original_im $i]
    }
    for {set i 0} {$i < [llength $image_words]} {incr i} {
      checkhex RESTORE_IM_$i [readhex [expr {0x00020000 + 4*$i}]] [lindex $original_im $i]
    }
    echo "IMEM_RESTORED=[llength $image_words] WORDS"
  } im_restore_failure]
}
set resume_rc 0
set resume_failure ""
if {$host_may_be_halted && !$stop_rc && !$vm_restore_rc && !$im_restore_rc} {
  set resume_rc [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_rc $resume_failure"
} elseif {$host_may_be_halted} {
  echo "HOST_HELD_HALTED_FOR_RECOVERY=1"
}
if {$result || $stop_rc || $vm_restore_rc || $im_restore_rc || $resume_rc} {
  echo "RUN_RESULT=FAIL CASE=$case_name $failure $stop_failure $vm_restore_failure $im_restore_failure"
} else {
  echo "RUN_RESULT=PASS CASE=$case_name OUTPUT=$output_word_count VMEM=$save_word_count IMEM=[llength $image_words]"
}
shutdown
